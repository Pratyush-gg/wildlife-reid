"""Gemini round 6, everything tested inside the sub07 stack:
1. whole-gallery HotSpotter LNBNN (faiss index over every gallery RootSIFT descriptor), and top-3 matching with
   local Hough voting on (log scale, rotation) plus MAGSAC, on the top 10 animals x 5 photos;
2. metric learning on MiewID: NCA, and SupCon (cross-encounter positives, nearest impostor animals in each batch)
   as a linear map started at WCCN and as a residual MLP, both written in numpy;
3. label propagation over the query graph, with WCCN edges or WCCN + query-query SIFT edges;
4. bagged gradient boosting (5 seeds).

python experiments/gemini6.py [--workers 7] [--threads 2] [--builds 3]
python experiments/gemini6.py --check      gradient check of the SupCon code
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
import fusion_tune as ft
import gemini4 as g4
from common import SEEDS, V3, _encounters, feats, load, make_split, map5, NEW_SHARE_V3
from encounter_sources import drop
from global_lib import _class_means, l2, pca_basis, t_sqrt

R = fusion.R
G6 = R / "D_g6"
SCORES = R / "gemini6_scores.pkl"
SPLITS = [f"seed{s}" for s in SEEDS] + ["test"]
_LAST = {}


# ---------- 1a. whole-gallery LNBNN

def lnbnn_job(sp, k_search=64, kv=20, nlist=8192, nprobe=8, keep=300, chunk=40):
    import faiss
    from sift_match import PK, prep
    faiss.omp_set_num_threads(8)
    tr, te = load()[:2]
    desc, off = np.load(PK / "desc.npy", mmap_mode="r"), np.load(PK / "off.npy")
    pos = pd.Index(np.load(PK / "ids.npy"))
    img = pd.concat([tr[tr.species == sp].id, te[te.species == sp].id]).to_numpy()
    ii = pos.get_indexer(img)
    cnt = off[ii + 1] - off[ii]
    owner = np.repeat(np.arange(len(img)), cnt).astype(np.int32)
    rows = lambda sel: np.concatenate([np.arange(off[k], off[k + 1]) for k in ii[sel]])
    gmask, qmask = {}, {}
    for s in SPLITS:
        gal, qry = (tr, te) if s == "test" else make_split(int(s[4:]), **V3)
        gmask[s] = np.isin(img, gal[gal.species == sp].id)
        qmask[s] = np.isin(img, qry[qry.species == sp].id)
    rng = np.random.default_rng(0)
    all_rows = rows(np.arange(len(img)))
    sample = np.sort(rng.choice(all_rows, min(320_000, len(all_rows)), replace=False))
    index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(128), 128, nlist, faiss.ScalarQuantizer.QT_8bit)
    index.train(prep(desc[sample]))
    for a in range(0, len(all_rows), 200_000):
        index.add(prep(desc[all_rows[a:a + 200_000]]))
    index.nprobe = nprobe
    out = {s: [] for s in SPLITS}
    for c in range(0, len(img), chunk):
        sel = np.arange(c, min(c + chunk, len(img)))
        D, I = index.search(prep(desc[rows(sel)]), k_search)
        D, nb = np.sqrt(np.maximum(D, 0)), owner[np.maximum(I, 0)]
        qo = np.repeat(sel, cnt[sel])
        for s in SPLITS:
            m = qmask[s][qo]
            if not m.any():
                continue
            valid = gmask[s][nb[m]] & (I[m] >= 0)
            cum = np.cumsum(valid, 1)
            take = valid & (cum <= kv)
            nxt = valid & (cum == kv + 1)
            dn = np.where(nxt.any(1), D[m][np.arange(m.sum()), nxt.argmax(1)], D[m][:, -1])
            vote = np.maximum(dn[:, None] - D[m], 0) * take
            f = pd.DataFrame({"q": np.repeat(qo[m], k_search), "g": nb[m].ravel(), "v": vote.ravel()})
            f = f[f.v > 0].groupby(["q", "g"], as_index=False).v.sum()
            out[s].append(f.sort_values("v", ascending=False).groupby("q").head(keep))
    for s in SPLITS:
        f = pd.concat(out[s]) if out[s] else pd.DataFrame({"q": [], "g": [], "v": []})
        np.savez(R / f"B_lnbnn_{sp}_{s}.npz", qid=img[f.q.to_numpy(int)], gid=img[f.g.to_numpy(int)],
                 score=f.v.to_numpy(np.float32))
    return ("lnbnn", None, sp, len(img))


def pair_source(name, field):
    def src(split, g, q):
        z = np.load(R / name(split, g.species.iloc[0]), allow_pickle=True)
        qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
        ok = (qi >= 0) & (gi >= 0)
        S = np.zeros((len(q), len(g)), np.float32)
        np.maximum.at(S, (qi[ok], gi[ok]), z[field][ok])
        _LAST[field] = S
        return S
    return src


src_lnbnn = pair_source(lambda split, sp: f"B_lnbnn_{sp}_{split}.npz", "score")
src_hough = pair_source(lambda split, sp: f"B_hough_{split}.npz", "magsac")


# ---------- 1b. top-3 matching + local Hough voting + MAGSAC

def hough_pair(qxy, qd, qN, gxy, gd, cv2):
    if qN is None or len(gd) < 4:
        return 0, 0
    S = qd @ gd.T
    t3 = np.argpartition(-S, 2, 1)[:, :3] if S.shape[1] > 3 else np.argsort(-S, 1)[:, :3]
    n1, kk = len(qd), t3.shape[1]
    qi, gj = np.repeat(np.arange(n1), kk), t3.ravel()
    B = (qN[qi][:, :, None] * kk + np.arange(kk)).reshape(len(qi), -1)
    v1 = qxy[qi[B]] - qxy[qi][:, None]
    v2 = gxy[gj[B]] - gxy[gj][:, None]
    l1, l2_ = np.linalg.norm(v1, axis=2), np.linalg.norm(v2, axis=2)
    ok = (l1 > 3) & (l2_ > 3)
    ls = np.log(np.maximum(l2_, 1e-6) / np.maximum(l1, 1e-6))
    rot = np.angle(np.exp(1j * (np.arctan2(v2[..., 1], v2[..., 0]) - np.arctan2(v1[..., 1], v1[..., 0]))))
    bs, br = np.clip(((ls + 2) / 0.25).astype(int), 0, 15), (((rot + np.pi) / (2 * np.pi / 24)).astype(int)) % 24
    if not ok.any():
        return 0, 0
    pk = np.bincount((bs * 24 + br)[ok], minlength=16 * 24).argmax()
    ps, pr = divmod(pk, 24)
    near = ok & (np.abs(bs - ps) <= 1) & (np.minimum((br - pr) % 24, (pr - br) % 24) <= 1)
    keep = near.sum(1) >= 2
    if keep.sum() < 5:
        return int(keep.sum()), 0
    a, b = qi[keep], gj[keep]
    best = pd.DataFrame({"a": a, "b": b, "s": S[a, b]}).sort_values("s", ascending=False).drop_duplicates("a")
    if len(best) < 5:
        return len(best), 0
    H, inl = cv2.findHomography(qxy[best.a.to_numpy()].astype(np.float32), gxy[best.b.to_numpy()].astype(np.float32),
                                cv2.USAC_MAGSAC, 10.0)
    return len(best), 0 if inl is None else int(inl.sum())


def units(seed, top_animals=10, top_photos=5):
    gal, qry = make_split(seed, **V3)
    out = []
    for sp in ("hyena", "leopard"):
        g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
        codes, names = pd.factorize(g.identity)
        photos = pd.Series(np.arange(len(g))).groupby(codes).indices
        S = g4.abest(seed, sp, g, q)
        M = g4.id_scores(S, codes, len(names))
        gid = g.id.to_numpy()
        for r, qid in enumerate(q.id):
            for t in np.argsort(-M[r])[:top_animals]:
                ph = photos[t]
                out += [(qid, x) for x in gid[ph[np.argsort(-S[r, ph])[:top_photos]]]]
    return out


class Images:
    def __init__(self):
        from sift_match import Store
        self.store, self.nb = Store("root", max_cached=1500), {}

    def get(self, i):
        from scipy.spatial import cKDTree
        xy, d = self.store.get(i)
        if i not in self.nb:
            if len(self.nb) > 1500:
                self.nb.clear()
            self.nb[i] = cKDTree(xy).query(xy, k=min(7, len(xy)))[1][:, 1:] if len(xy) > 7 else None
        return xy, d, self.nb[i]


def hough_job(seed):
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    im, res = Images(), []
    for qid, gid in units(seed):
        qxy, qd, qN = im.get(qid)
        gxy, gd, _ = im.get(gid)
        res.append((qid, gid, *hough_pair(qxy, qd, qN, gxy, gd, cv2)))
    f = pd.DataFrame(res, columns=["qid", "gid", "kept", "magsac"])
    np.savez(R / f"B_hough_seed{seed}.npz", qid=f.qid.to_numpy(), gid=f.gid.to_numpy(),
             kept=f.kept.to_numpy(np.float32), magsac=f.magsac.to_numpy(np.float32))
    return ("hough", seed, None, (len(f), float(f.kept.mean()), float(f.magsac.mean())))


# ---------- 3a. query-query SIFT for validation queries

def qq_job(seed, k=10):
    import cv2
    from final_stack_submission import query_cos
    from sift_match import _nn2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    im = Images()
    gal, qry = make_split(seed, **V3)
    res = []
    for sp in ("hyena", "leopard"):
        g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
        C = query_cos(g, q)
        np.fill_diagonal(C, -np.inf)
        nb = np.argpartition(-C, k, 1)[:, :k]
        pairs = {(min(a, b), max(a, b)) for a in range(len(q)) for b in nb[a]}
        ids = q.id.to_numpy()
        for a, b in pairs:
            axy, ad, _ = im.get(ids[a])
            bxy, bd, _ = im.get(ids[b])
            n = 0
            if len(ad) > 2 and len(bd) > 2:
                S = ad @ bd.T
                jf, s1f, s2f = _nn2(S, 1)
                jb, s1b, s2b = _nn2(S, 0)
                dist = lambda s: np.sqrt(np.maximum(2 - 2 * s, 0))
                fw, bw = dist(s1f) / np.maximum(dist(s2f), 1e-6) < 0.8, dist(s1b) / np.maximum(dist(s2b), 1e-6) < 0.8
                m = np.unique(np.concatenate([np.column_stack([np.flatnonzero(fw), jf[fw]]),
                                              np.column_stack([jb[bw], np.flatnonzero(bw)])]), axis=0)
                if len(m) >= 3:
                    _, inl = cv2.estimateAffinePartial2D(axy[m[:, 0]], bxy[m[:, 1]], method=cv2.RANSAC,
                                                         ransacReprojThreshold=10.0, maxIters=2000)
                    n = 0 if inl is None else int(inl.sum())
            res.append((ids[a], ids[b], n))
    f = pd.DataFrame(res, columns=["a", "b", "inliers"])
    np.savez(R / f"B_qqv_seed{seed}.npz", a=f.a.to_numpy(), b=f.b.to_numpy(), inliers=f.inliers.to_numpy(np.float32))
    return ("qq", seed, None, (len(f), float((f.inliers >= 10).mean())))


# ---------- 2. metric learning

def wccn_parts(g, q, d=1024, lam=0.3):
    """The A_best WCCN map as one matrix: z = l2((x - mu) @ W0) on signed-sqrt MiewID."""
    Ag, Aq = t_sqrt(feats(g), feats(q))
    mu = Ag.mean(0)
    P, _ = pca_basis(Ag - mu, d)
    ids = g.identity.to_numpy()
    A = (Ag - mu) @ P
    Rr = A - _class_means(A, ids)
    Sw = Rr.T @ Rr / max(len(Rr) - len(set(ids)), 1)
    Sw += lam * np.trace(Sw) / d * np.eye(d)
    ev, V = np.linalg.eigh(Sw)
    return (Ag - mu).astype(np.float32), (Aq - mu).astype(np.float32), (P @ (V / np.sqrt(ev))).astype(np.float32)


def src_nca(split, g, q, dim=256):
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NeighborhoodComponentsAnalysis
    Xg, Xq, W0 = wccn_parts(g, q)
    Zg, Zq = l2(Xg @ W0), l2(Xq @ W0)
    pca = PCA(dim, random_state=0).fit(Zg)
    nca = NeighborhoodComponentsAnalysis(dim, init="identity", max_iter=40, random_state=0)
    nca.fit(pca.transform(Zg), g.identity.to_numpy())
    S = l2(nca.transform(pca.transform(Zq))) @ l2(nca.transform(pca.transform(Zg))).T
    _LAST["nca"] = S.astype(np.float32)
    return _LAST["nca"]


def supcon_grad(params, Xb, y, W0, mlp, tau, mask, lam):
    """SupCon loss and gradients. Linear: Y = X (W0 + D). MLP: Y = X W0 + relu(X A + a) * mask @ B."""
    if mlp:
        A, a, B = params
        Hp = Xb @ A + a
        H = np.maximum(Hp, 0) * mask
        Y = Xb @ W0 + H @ B
    else:
        Y = Xb @ (W0 + params[0])
    nrm = np.linalg.norm(Y, axis=1, keepdims=True) + 1e-9
    Z = Y / nrm
    S = Z @ Z.T / tau
    np.fill_diagonal(S, -np.inf)
    lse = np.logaddexp.reduce(S, axis=1, keepdims=True)
    Pm = np.exp(S - lse)
    pos = (y[:, None] == y[None]) & ~np.eye(len(y), dtype=bool)
    npos = pos.sum(1)
    anc = npos > 0
    logp = np.where(pos, S - lse, 0)
    loss = -(logp.sum(1)[anc] / npos[anc]).mean()
    G = (Pm - pos / np.maximum(npos, 1)[:, None]) * anc[:, None] / anc.sum()
    dZ = (G + G.T) @ Z / tau
    dY = (dZ - Z * (dZ * Z).sum(1, keepdims=True)) / nrm
    if mlp:
        reg = lam * (B ** 2).sum()
        dH = (dY @ B.T) * (Hp > 0) * mask
        return loss + reg, [Xb.T @ dH, dH.sum(0), H.T @ dY + 2 * lam * B]
    w = (W0 ** 2).sum()
    return loss + lam * (params[0] ** 2).sum() / w, [Xb.T @ dY + 2 * lam * params[0] / w]


def supcon_fit(X, ids, enc, W0, mlp, steps=400, tau=0.1, hidden=512, p_drop=0.2, seed=0, lr=0.02):
    rng = np.random.default_rng(seed)
    sx = X.std()
    Xs, W0s = X / sx, W0 * sx
    animals, inv = np.unique(ids, return_inverse=True)
    photos = pd.Series(np.arange(len(ids))).groupby(inv).indices
    Z0 = l2(Xs @ W0s)
    Cm = l2(np.stack([Z0[photos[k]].mean(0) for k in range(len(animals))]))
    Sa = Cm @ Cm.T
    np.fill_diagonal(Sa, -np.inf)
    imp = np.argsort(-Sa, 1)[:, :3]
    multi = np.array([k for k in range(len(animals)) if len(photos[k]) > 1])
    if mlp:
        params = [rng.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], hidden)).astype(np.float32),
                  np.zeros(hidden, np.float32), np.zeros((hidden, W0.shape[1]), np.float32)]
        lrs, lam = [lr / 20] * 3, 1e-4
    else:
        params, lam = [np.zeros_like(W0s)], 1.0
        lrs = [lr * float(np.sqrt((W0s ** 2).mean()))]
    m1, m2 = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        seeds = rng.choice(multi, min(32, len(multi)), replace=False)
        rows = []
        for k in np.unique(np.r_[seeds, imp[seeds].ravel()]):
            p = photos[k]
            first = rng.choice(p)
            if len(p) == 1:
                rows.append(first)
                continue
            other = p[(enc[p] != enc[first])]
            rows += [first, rng.choice(other if len(other) else p[p != first])]
        rows = np.array(rows)
        mask = ((rng.random((len(rows), hidden)) > p_drop) / (1 - p_drop)).astype(np.float32) if mlp else None
        _, grads = supcon_grad(params, Xs[rows], inv[rows], W0s, mlp, tau, mask, lam)
        f = 0.5 * (1 + np.cos(np.pi * t / steps))
        for i, gr in enumerate(grads):
            m1[i] = 0.9 * m1[i] + 0.1 * gr
            m2[i] = 0.999 * m2[i] + 0.001 * gr ** 2
            params[i] -= lrs[i] * f * (m1[i] / (1 - 0.9 ** t)) / (np.sqrt(m2[i] / (1 - 0.999 ** t)) + 1e-8)
    if mlp:
        A, a, B = params
        return lambda X: l2((X / sx) @ W0s + np.maximum((X / sx) @ A + a, 0) @ B)
    return lambda X: l2((X / sx) @ (W0s + params[0]))


def supcon_source(mlp):
    def src(split, g, q):
        Xg, Xq, W0 = wccn_parts(g, q)
        f = supcon_fit(Xg, g.identity.to_numpy(), np.asarray(_encounters(g, 0.85)), W0, mlp,
                       **(dict(steps=200, lr=0.005) if mlp else dict(steps=100, lr=0.002)))
        S = (f(Xq) @ f(Xg).T).astype(np.float32)
        _LAST["supcon_mlp" if mlp else "supcon_lin"] = S
        return S
    return src


src_supcon_lin, src_supcon_mlp = supcon_source(False), supcon_source(True)


def grad_check():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(12, 7)).astype(np.float64)
    y = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 5, 5, 6])
    W0 = rng.normal(size=(7, 5))
    for mlp in (False, True):
        params = ([rng.normal(size=(7, 4)), rng.normal(size=4), rng.normal(size=(4, 5)) * 0.3] if mlp
                  else [rng.normal(size=(7, 5)) * 0.1])
        mask = np.ones((12, 4))
        _, grads = supcon_grad(params, X, y, W0, mlp, 0.5, mask, 0.01)
        for i, p in enumerate(params):
            idx = tuple(rng.integers(0, s) for s in p.shape)
            old = p[idx]
            p[idx] = old + 1e-6
            lp = supcon_grad(params, X, y, W0, mlp, 0.5, mask, 0.01)[0]
            p[idx] = old - 1e-6
            lm = supcon_grad(params, X, y, W0, mlp, 0.5, mask, 0.01)[0]
            p[idx] = old
            num = (lp - lm) / 2e-6
            assert abs(num - grads[i][idx]) < 1e-5 * max(1, abs(num)), (mlp, i, num, grads[i][idx])
    print("SupCon gradients match finite differences")


# ---------- build and cells

NEW_SOURCES = [src_lnbnn, src_hough, src_nca, src_supcon_lin, src_supcon_mlp]  # indices 7..11


def build_job(seed, sp):
    from final_stack_submission import query_cos
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, ft.sources() + NEW_SOURCES)
    d["Cw"] = query_cos(g, q)
    codes, names = pd.factorize(g.identity)
    known = np.flatnonzero(pd.Index(names).get_indexer(q.identity) >= 0)
    t = pd.Index(names).get_indexer(q.identity.to_numpy()[known])
    rank = {}
    mats = {"wccn": g4.abest(seed, sp, g, q), "lnbnn (best photo)": _LAST["score"], "nca": _LAST["nca"],
            "supcon linear": _LAST["supcon_lin"], "supcon mlp": _LAST["supcon_mlp"]}
    for name, S in mats.items():
        M = g4.id_scores(S[known], codes, len(names))
        rank[name] = (M > M[np.arange(len(t)), t][:, None]).sum(1)
    Ssum = np.zeros((len(known), len(names)), np.float32)
    np.add.at(Ssum, (np.arange(len(known))[:, None], codes[None]), _LAST["score"][known])
    rank["lnbnn (animal sum)"] = (Ssum > Ssum[np.arange(len(t)), t][:, None]).sum(1)
    miss = rank["wccn"] >= 30
    d["rescue"] = {"known": len(t), "wccn misses": int(miss.sum()),
                   **{f"{n} top1": float((r == 0).mean()) for n, r in rank.items()},
                   **{f"{n} top30": float((r < 30).mean()) for n, r in rank.items()},
                   **{f"misses in {n} top30": int((r[miss] < 30).sum()) for n, r in rank.items() if n != "wccn"}}
    tmp = G6 / f"{seed}_{sp}.tmp"
    pd.to_pickle(d, tmp)
    tmp.replace(G6 / f"{seed}_{sp}.pkl")
    return ("build", seed, sp, d["rescue"])


class Bag:
    def fit(self, X, y):
        self.ms = [HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                                  l2_regularization=1.0, random_state=s).fit(X, y) for s in range(5)]
        return self

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.ms], 0)


_model = fusion.model
fusion.model = lambda kind: Bag() if kind == "hgbbag" else _model(kind)


def propagate(d, Cw, p, pn, edges=None, k=10, alpha=0.8, iters=15):
    P, Q = d["P"].copy(), d["Q"].copy()
    qi, j = P.qi.to_numpy(), P.j.to_numpy()
    C = Cw.copy()
    np.fill_diagonal(C, -np.inf)
    W = np.zeros_like(C)
    nb = np.argpartition(-C, k, 1)[:, :k]
    W[np.arange(len(C))[:, None], nb] = np.clip(np.take_along_axis(C, nb, 1), 0, 1)
    W = np.maximum(W, W.T)
    if edges is not None:
        W = np.maximum(W, edges)
    dg = np.sqrt(W.sum(1)) + 1e-9
    S = W / dg[:, None] / dg[None]
    M = np.zeros((len(Q), len(d["names"])), np.float32)
    M[qi, j] = p
    F, Fn = M.copy(), pn.copy()
    for _ in range(iters):
        F, Fn = alpha * S @ F + (1 - alpha) * M, alpha * S @ Fn + (1 - alpha) * pn
    P["lp"], P["lp_share"] = F[qi, j], F[qi, j] / (F.sum(1)[qi] + 1e-9)
    Q["lp_new"] = Fn
    return dict(d, P=P.merge(Q[["lp_new"]], left_on="qi", right_index=True, how="left"), Q=Q)


def sift_edges(d, seed):
    z = np.load(R / f"B_qqv_seed{seed}.npz", allow_pickle=True)
    pos = pd.Index(d["ids"])
    a, b = pos.get_indexer(z["a"]), pos.get_indexer(z["b"])
    ok = (a >= 0) & (b >= 0)
    E = np.zeros((len(pos), len(pos)), np.float32)
    w = z["inliers"][ok] / (z["inliers"][ok] + 10)
    E[a[ok], b[ok]] = w
    E[b[ok], a[ok]] = w
    return E


VARIANTS = {  # name: (kept new sources, label propagation graph, bagged gbm)
    "sub07": ([], None, False),
    "+ whole-gallery LNBNN": ([7], None, False),
    "+ top-3 Hough + MAGSAC": ([8], None, False),
    "+ NCA": ([9], None, False),
    "+ SupCon linear": ([10], None, False),
    "+ SupCon MLP": ([11], None, False),
    "+ label propagation, WCCN graph": ([], "wccn", False),
    "+ label propagation, WCCN + SIFT graph": ([], "sift", False),
    "+ bagged GBM (5 seeds)": ([], None, True),
    "+ everything": ([7, 8, 9, 10, 11], "sift", True),
}


def cell_job(variant, seed, sp):
    keep, graph, bag = VARIANTS[variant]
    d = pd.read_pickle(G6 / f"{seed}_{sp}.pkl")
    Cw = d["Cw"]
    d = drop(d, [s for s in range(7, 12) if s not in keep])
    p1, pn1 = fusion.crossfit(d, "lr", True)
    d = ft.beliefs(d, Cw, p1, pn1, "r1")
    if graph:
        d = propagate(d, Cw, p1, pn1, sift_edges(d, seed) if graph == "sift" else None)
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgbbag" if bag else "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    s = map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
    return ("cell", seed, sp, (variant, s))


def main():
    if "--check" in sys.argv:
        grad_check()
        return
    a = ft.args()
    G6.mkdir(exist_ok=True)
    t0 = time.time()
    scores = pd.read_pickle(SCORES) if SCORES.exists() else {}
    have = lambda f: (R / f).exists()
    done = {"lnbnn": {sp for sp in ft.COUNT if have(f"B_lnbnn_{sp}_test.npz")},
            "hough": {s for s in SEEDS if have(f"B_hough_seed{s}.npz")},
            "qq": {s for s in SEEDS if have(f"B_qqv_seed{s}.npz")},
            "build": {(s, sp) for s in SEEDS for sp in ft.COUNT if (G6 / f"{s}_{sp}.pkl").exists()}}
    sent = set()
    rescue = {}

    def ready():
        jobs = []
        for s in SEEDS:
            for sp in ft.COUNT:
                if (s, sp) not in done["build"] and sp in done["lnbnn"] and s in done["hough"] and ("b", s, sp) not in sent:
                    jobs.append(("build", s, sp))
                    sent.add(("b", s, sp))
                if (s, sp) in done["build"] and s in done["qq"] and ("c", s, sp) not in sent:
                    jobs += [("cell", v, s, sp) for v in VARIANTS if s not in scores.get(((v, "lr+hgb"), sp), {})]
                    sent.add(("c", s, sp))
        return jobs

    todo = [("lnbnn", sp) for sp in ft.COUNT if sp not in done["lnbnn"]]
    todo += [("qq", s) for s in SEEDS if s not in done["qq"]] + [("hough", s) for s in SEEDS if s not in done["hough"]]
    for key in done["build"]:
        rescue[key] = pd.read_pickle(G6 / f"{key[0]}_{key[1]}.pkl")["rescue"]
    todo += ready()

    def on_done(job, out, free):
        kind, seed, sp, res = out
        el = f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free"
        if kind == "cell":
            variant, s = res
            scores.setdefault(((variant, "lr+hgb"), sp), {})[seed] = s
            pd.to_pickle(scores, SCORES)
            print(f"done {variant} seed {seed} {sp}: {s:.4f} ({el})", flush=True)
            return []
        if kind == "lnbnn":
            done["lnbnn"].add(sp)
        elif kind == "build":
            done["build"].add((seed, sp))
            rescue[seed, sp] = res
        else:
            done[kind].add(seed)
        print(f"{kind} {seed if seed is not None else ''} {sp or ''}: {res if kind != 'build' else 'built'} ({el})", flush=True)
        return ready()

    ft.schedule(todo, {"lnbnn": lnbnn_job, "hough": hough_job, "qq": qq_job, "build": build_job, "cell": cell_job},
                on_done, a, heavy=("lnbnn", "hough", "build"))
    print("\nRetrieval alone and shortlist rescue (known queries, mean over seeds; misses summed)")
    for sp in ft.COUNT:
        r = pd.DataFrame([rescue[s, sp] for s in SEEDS if (s, sp) in rescue])
        print(f"  {sp}:")
        for c in r.columns:
            v = r[c].sum() if ("miss" in c or c == "known") else r[c].mean()
            print(f"    {c:40s} {v:.3f}" if isinstance(v, float) and v < 1 else f"    {c:40s} {int(v)}")
    ft.summary(scores, ("sub07", "lr+hgb"))
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
