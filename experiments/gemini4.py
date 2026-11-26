"""Gemini round 4: where sub07 loses points, a train-vs-test check, and three new sources tested inside sub07.

- XQDA: metric from cross-encounter same-animal pairs vs the 15 closest other animals, on MiewID.
- VLAD: centre-weighted, intra-normalised RootSIFT VLAD (64 words), PCA 1024, then WCCN.
- LPM: mutual nearest RootSIFT matches without a ratio test, kept when nearby keypoints agree, on the top 10
  animals x 5 photos per query; plus the union of matched query keypoints over an animal's 5 photos.

python experiments/gemini4.py [--workers 7] [--threads 2] [--builds 3] [--min-free 1.0]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
import fusion_tune as ft
from common import NEW, NEW_SHARE_V3, SEEDS, V3, _encounters, feats, load, make_split, map5
from encounter_sources import drop, wccn
from global_lib import pca_basis, t_sqrt, t_wccn

R = fusion.R
G4 = R / "D_g4"
SCORES = R / "gemini4_scores.pkl"
VLAD = R / "B_vlad_pca.npy"
_LAST = {}


def src_xqda(split, g, q, d=512, k_neg=15, dim=256, a=0.01):
    from scipy.linalg import eigh
    Ag, Aq = t_sqrt(feats(g), feats(q))
    mu = Ag.mean(0)
    P, _ = pca_basis(Ag - mu, d)
    Ag, Aq = (Ag - mu) @ P, (Aq - mu) @ P
    ids, enc = g.identity.to_numpy(), np.asarray(_encounters(g, 0.85))

    def scatter(X):  # sum over pairs of (xi - xj)(xi - xj)^T, and the number of pairs
        s = X.sum(0)
        return len(X) * X.T @ X - np.outer(s, s), len(X) * (len(X) - 1) / 2

    Sp, n_animals = np.zeros((d, d)), 0
    for idx in pd.Series(np.arange(len(g))).groupby(ids).indices.values():
        C, n = scatter(Ag[idx])
        for e in np.unique(enc[idx]):
            c, m = scatter(Ag[idx][enc[idx] == e])
            C, n = C - c, n - m
        if n > 0:
            Sp, n_animals = Sp + C / n, n_animals + 1
    Sp /= max(n_animals, 1)
    Zw = wccn(g, q)[0]
    S = Zw @ Zw.T
    S[ids[:, None] == ids[None]] = -np.inf
    nn = np.argpartition(-S, k_neg, 1)[:, :k_neg]
    D = (Ag[:, None, :] - Ag[nn]).reshape(-1, d).astype(np.float32)
    Sm = D.T @ D / len(D)
    ev, W = eigh(Sm, Sp + a * np.trace(Sp) / d * np.eye(d))
    W, m = W[:, -dim:], np.clip(1 - 1 / ev[-dim:], 0, None)
    Zg, Zq = Ag @ W, Aq @ W
    dist = (Zq ** 2 @ m)[:, None] + (Zg ** 2 @ m)[None] - 2 * (Zq * m) @ Zg.T
    _LAST["xqda"] = S_ = (-dist).astype(np.float32)
    return S_


def build_vlad(k=64, n_sample=200_000, dim=1024):
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import PCA
    from sift_match import PK, prep
    desc, xy = np.load(PK / "desc.npy", mmap_mode="r"), np.load(PK / "xy.npy", mmap_mode="r")
    off, ids = np.load(PK / "off.npy"), np.load(PK / "ids.npy")
    tr = np.flatnonzero(np.char.startswith(ids, "tr_"))
    rows = np.concatenate([np.arange(off[i], off[i + 1]) for i in tr])
    rows = np.sort(np.random.default_rng(0).choice(rows, n_sample, replace=False))
    C = MiniBatchKMeans(k, batch_size=8192, n_init=3, random_state=0).fit(prep(desc[rows])).cluster_centers_
    C = C.astype(np.float32)
    half = 0.5 * (C ** 2).sum(1)
    out = np.zeros((len(ids), k * 128), np.float32)
    for i in range(len(ids)):
        a, b = off[i], off[i + 1]
        if b - a < 2:
            continue
        D, P = prep(np.asarray(desc[a:b])), np.asarray(xy[a:b])
        lo, hi = P.min(0), P.max(0)
        w = np.exp(-0.5 * (((P - (lo + hi) / 2) / np.maximum((hi - lo) / 2, 1)) ** 2).sum(1)).astype(np.float32)
        Wm = np.zeros((b - a, k), np.float32)
        Wm[np.arange(b - a), (D @ C.T - half).argmax(1)] = w
        Rk = Wm.T @ D - Wm.sum(0)[:, None] * C
        Rk /= np.linalg.norm(Rk, axis=1, keepdims=True) + 1e-9
        v = np.sign(Rk.ravel()) * np.sqrt(np.abs(Rk.ravel()))
        out[i] = v / (np.linalg.norm(v) + 1e-9)
    pca = PCA(dim, svd_solver="randomized", random_state=0).fit(out[tr])
    np.save(VLAD, pca.transform(out).astype(np.float32))


def src_vlad(split, g, q):
    from sift_match import PK
    Z, pos = np.load(VLAD, mmap_mode="r"), pd.Index(np.load(PK / "ids.npy"))
    Zg, Zq = t_wccn(np.asarray(Z[pos.get_indexer(g.id)]), np.asarray(Z[pos.get_indexer(q.id)]), g, d=512, lam=0.3)
    _LAST["vlad"] = S = (Zq @ Zg.T).astype(np.float32)
    return S


def src_lpm(split, g, q):
    z = np.load(R / f"B_lpm_{split}.npz")
    qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
    ok = (qi >= 0) & (gi >= 0)
    S = np.zeros((len(q), len(g)), np.float32)
    np.maximum.at(S, (qi[ok], gi[ok]), z["lpm"][ok])
    return S


def add_union(d, split):
    z = np.load(R / f"B_lpmu_{split}.npz")
    u = pd.DataFrame({"q": z["qid"], "i": z["identity"], "lpm_union": z["union"], "lpm_hull": z["hull"]})
    P = d["P"].copy()
    key = pd.DataFrame({"q": d["ids"][P.qi.to_numpy()], "i": d["names"][P.j.to_numpy()]})
    m = key.merge(u, on=["q", "i"], how="left")
    P["lpm_union"], P["lpm_hull"] = m.lpm_union.fillna(0).to_numpy(), m.lpm_hull.fillna(0).to_numpy()
    return dict(d, P=P)


def abest(seed, sp, g, q):
    z = np.load(R / f"A_best_seed{seed}.npz", allow_pickle=True)
    return z[f"{sp}_S"][fusion._index(z[f"{sp}_qid"], q.id)][:, fusion._index(z[f"{sp}_gid"], g.id)]


def id_scores(S, codes, J):
    M = np.full((len(S), J), -np.inf, np.float32)
    np.maximum.at(M, (np.arange(len(S))[:, None], codes[None]), S)
    return M


def lpm_job(seed, top_animals=10, top_photos=5):
    import cv2
    from scipy.spatial import cKDTree
    from sift_match import Store
    store, nbrs = Store("root", max_cached=1500), {}

    def get(i):
        xy, d = store.get(i)
        if i not in nbrs:
            if len(nbrs) > 1500:
                nbrs.clear()
            nbrs[i] = cKDTree(xy).query(xy, k=min(7, len(xy)))[1][:, 1:] if len(xy) > 2 else None
        return xy, d, nbrs[i]

    gal, qry = make_split(seed, **V3)
    units = []
    for sp in ("hyena", "leopard"):
        g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
        codes, names = pd.factorize(g.identity)
        photos = pd.Series(np.arange(len(g))).groupby(codes).indices
        S = abest(seed, sp, g, q)
        M = id_scores(S, codes, len(names))
        gid = g.id.to_numpy()
        for r, qid in enumerate(q.id):
            for t in np.argsort(-M[r])[:top_animals]:
                ph = photos[t]
                units.append((qid, names[t], gid[ph[np.argsort(-S[r, ph])[:top_photos]]]))
    pairs, unions = [], []
    for qid, ident, gids in units:
        qxy, qd, qN = get(qid)
        kept = []
        for gi in gids:
            gxy, gd, gN = get(gi)
            n = 0
            if qN is not None and gN is not None:
                Sm = qd @ gd.T
                jf, jb = Sm.argmax(1), Sm.argmax(0)
                I = np.flatnonzero(jb[jf] == np.arange(len(jf)))
                if len(I) >= 3:
                    m1 = np.full(len(qd), -1)
                    m1[I] = jf[I]
                    Pn, Tn = m1[qN[I]], gN[m1[I]]
                    cnt = ((Pn[:, :, None] == Tn[:, None, :]) & (Pn[:, :, None] >= 0)).any(2).sum(1)
                    kept.append(I[cnt >= 2])
                    n = int((cnt >= 2).sum())
            pairs.append((qid, gi, n))
        u = np.unique(np.concatenate(kept)) if kept else np.array([], int)
        hull = 0.0
        if len(u) >= 3:
            ext = np.maximum(np.ptp(qxy, 0), 1.0)
            hull = float(cv2.contourArea(cv2.convexHull(qxy[u].astype(np.float32)))) / float(ext[0] * ext[1])
        unions.append((qid, ident, len(u), hull))
    p, u = list(zip(*pairs)), list(zip(*unions))
    np.savez(R / f"B_lpm_seed{seed}.npz", qid=np.array(p[0]), gid=np.array(p[1]), lpm=np.array(p[2], np.float32))
    np.savez(R / f"B_lpmu_seed{seed}.npz", qid=np.array(u[0]), identity=np.array(u[1]),
             union=np.array(u[2], np.float32), hull=np.array(u[3], np.float32))
    return ("lpm", seed, None, (len(pairs), float(np.mean(p[2])), float(np.mean(u[2]))))


def build_job(seed, sp):
    from final_stack_submission import query_cos
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, ft.sources() + [src_xqda, src_vlad, src_lpm])
    d["Cw"] = query_cos(g, q)
    codes, names = pd.factorize(g.identity)
    known = np.flatnonzero(pd.Index(names).get_indexer(q.identity) >= 0)
    t = pd.Index(names).get_indexer(q.identity.to_numpy()[known])
    rank = {}
    for name, S in (("wccn", abest(seed, sp, g, q)), ("xqda", _LAST["xqda"]), ("vlad", _LAST["vlad"])):
        M = id_scores(S[known], codes, len(names))
        rank[name] = (M > M[np.arange(len(t)), t][:, None]).sum(1)
    miss = rank["wccn"] >= 30
    d["rescue"] = {"known": len(t), "wccn misses": int(miss.sum()),
                   **{f"{n} top-30 recall": float((rank[n] < 30).mean()) for n in rank},
                   **{f"misses in {n} top-{k}": int((rank[n][miss] < k).sum()) for n in ("xqda", "vlad") for k in (10, 30)}}
    tmp = G4 / f"{seed}_{sp}.tmp"
    pd.to_pickle(d, tmp)
    tmp.replace(G4 / f"{seed}_{sp}.pkl")
    return ("build", seed, sp, d["rescue"])


VARIANTS = {  # name: (dropped sources, LPM union columns); sources 6 spread, 7 XQDA, 8 VLAD, 9 LPM
    "sub07": ([7, 8, 9], False),
    "+ XQDA": ([8, 9], False),
    "+ VLAD": ([7, 9], False),
    "+ LPM": ([7, 8], False),
    "+ LPM + union": ([7, 8], True),
    "LPM + union instead of spread": ([6, 7, 8], True),
    "+ all three": ([], True),
}


def breakdown(d, preds, share):
    """Weighted MAP@5 loss by cause; the parts add up to 1 - MAP@5."""
    lab = np.asarray(d["label"])
    in_cand = d["P"].groupby("qi").y.max().reindex(range(len(lab)), fill_value=0).to_numpy()
    is_new = lab == NEW
    w = np.where(is_new, share / is_new.sum(), (1 - share) / (~is_new).sum())
    out = {}
    for i, (p, t) in enumerate(zip(preds, lab)):
        p = list(p)[:5]
        loss = 1 - (1 / (p.index(t) + 1) if t in p else 0)
        if loss == 0:
            continue
        if t == NEW:
            c = "new animal: NEW not first"
        elif not in_cand[i]:
            c = "known: true animal not in top 30"
        elif NEW in p and (t not in p or p.index(NEW) < p.index(t)):
            c = "known: NEW ranked above it"
        else:
            c = "known: other animals ranked above it"
        out[c] = out.get(c, 0) + w[i] * loss
    return out


def cell_job(variant, seed, sp):
    dropped, union = VARIANTS[variant]
    d = pd.read_pickle(G4 / f"{seed}_{sp}.pkl")
    Cw = d["Cw"]
    d = drop(d, dropped)
    if union:
        d = add_union(d, f"seed{seed}")
    d = ft.beliefs(d, Cw, *fusion.crossfit(d, "lr", True), "r1")
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    preds = fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp])
    s = {"lr+hgb": map5(preds, d["label"], NEW_SHARE_V3[sp])}
    return ("cell", seed, sp, (variant, s, breakdown(d, preds, NEW_SHARE_V3[sp]) if variant == "sub07" else None))


def adv_job(sp):
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    tr, te = load()[:2]
    a, b = t_sqrt(feats(tr[tr.species == sp]), feats(te[te.species == sp]))
    X, y = np.vstack([a, b]), np.r_[np.zeros(len(a)), np.ones(len(b))]
    X = PCA(256, random_state=0).fit_transform(X)
    p = cross_val_predict(LogisticRegression(C=0.1, max_iter=3000), X, y,
                          cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    return ("adv", None, sp, roc_auc_score(y, p))


def main():
    a = ft.args()
    G4.mkdir(exist_ok=True)
    t0 = time.time()
    if not VLAD.exists():
        build_vlad()
        print(f"VLAD built ({(time.time() - t0) / 60:.0f} min)", flush=True)
    scores = pd.read_pickle(SCORES) if SCORES.exists() else {}
    info = {"rescue": {}, "breakdown": {}, "auc": {}}
    builds = lambda s: [("build", s, sp) for sp in ft.COUNT if not (G4 / f"{s}_{sp}.pkl").exists()]
    cells = lambda s, sp: [("cell", v, s, sp) for v in VARIANTS if s not in scores.get(((v, "lr+hgb"), sp), {})
                           or (v == "sub07" and (s, sp) not in info["breakdown"])]
    todo = [("adv", sp) for sp in ft.COUNT]
    for s in SEEDS:
        if not (R / f"B_lpmu_seed{s}.npz").exists():
            todo.append(("lpm", s))
        else:
            todo += builds(s)
            for sp in ft.COUNT:
                if (G4 / f"{s}_{sp}.pkl").exists():
                    info["rescue"][s, sp] = pd.read_pickle(G4 / f"{s}_{sp}.pkl")["rescue"]
                    todo += cells(s, sp)

    def on_done(job, out, free):
        kind, seed, sp, res = out
        el = f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free"
        if kind == "adv":
            info["auc"][sp] = res
            print(f"train vs test AUC {sp}: {res:.3f} ({el})", flush=True)
            return []
        if kind == "lpm":
            print(f"LPM seed {seed}: {res[0]} pairs, mean kept {res[1]:.1f}, mean union {res[2]:.1f} ({el})", flush=True)
            return builds(seed)
        if kind == "build":
            info["rescue"][seed, sp] = res
            print(f"built seed {seed} {sp} ({el})", flush=True)
            return cells(seed, sp)
        variant, s, bd = res
        scores.setdefault(((variant, "lr+hgb"), sp), {})[seed] = s["lr+hgb"]
        pd.to_pickle(scores, SCORES)
        if bd is not None:
            info["breakdown"][seed, sp] = bd
        print(f"done {variant} seed {seed} {sp}: {s['lr+hgb']:.4f} ({el})", flush=True)
        return []

    ft.schedule(todo, {"adv": adv_job, "lpm": lpm_job, "build": build_job, "cell": cell_job}, on_done, a,
                heavy=("build", "lpm"))

    print("\nWhere sub07 loses points (weighted MAP@5 loss, mean over seeds)")
    for sp in ft.COUNT:
        bd = pd.DataFrame([info["breakdown"][s, sp] for s in SEEDS if (s, sp) in info["breakdown"]]).fillna(0).mean()
        print(f"  {sp}: total {bd.sum():.4f}; " + "; ".join(f"{c} {v:.4f} ({v / bd.sum():.0%})" for c, v in bd.items()))
    print("\nShortlist rescue (known queries, all seeds)")
    for sp in ft.COUNT:
        r = pd.DataFrame([info["rescue"][s, sp] for s in SEEDS if (s, sp) in info["rescue"]])
        tot = r[[c for c in r.columns if not c.endswith("recall")]].sum()
        rec = r[[c for c in r.columns if c.endswith("recall")]].mean()
        print(f"  {sp}: " + ", ".join(f"{c} {int(v)}" for c, v in tot.items()) + "; " +
              ", ".join(f"{c} {v:.3f}" for c, v in rec.items()))
    ft.summary(scores, ("sub07", "lr+hgb"))
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
