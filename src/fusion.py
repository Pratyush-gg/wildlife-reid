"""Score fusion: per-(query, identity) features -> cross-fitted pair model P(j) and query model P(new),
ranked together after a prior correction to the test new share.

Usage: python src/fusion.py [source ...]   source = miewid | npz:<prefix> | pairs:<prefix>:<key>
The first source defines the top-K candidate identities.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import NEW, NEW_SHARE_V3, SEEDS, V2, V3, feats, load, make_split, map5

R = Path(__file__).resolve().parents[1] / "results"
SPECIES = ("hyena", "leopard")
K = 15          # candidate identities per query (CLI token K=<n>)
USE_VP = False  # viewpoint-coverage features (CLI token vp)
CAND = None     # optional (prim, split, g, q, names) -> candidate identity indices per query, replaces the top K
ROUND1 = False  # sub02 feature set: no per-source top-1 query features (CLI token r1)
CLUST_T = 0.6   # cosine level for query-query clustering


def norm(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def src_miewid(split, g, q):
    return norm(feats(q)) @ norm(feats(g)).T


def _index(ids, want):
    ix = pd.Index(ids).get_indexer(want)
    assert (ix >= 0).all(), "source file does not cover all ids of this split"
    return ix


def src_npz(prefix):
    """Image-level scores from results/<prefix>_<split>.npz."""
    def f(split, g, q):
        z = np.load(R / f"{prefix}_{split}.npz", allow_pickle=True)
        sp = g.species.iloc[0]
        S = z[f"{sp}_S"]
        return S[_index(z[f"{sp}_qid"], q.id)][:, _index(z[f"{sp}_gid"], g.id)].astype(float)
    return f


def src_pairs(prefix, key, fire=10):
    """log1p of shortlist pair counts (0 outside the shortlist); counts >= fire also give "firing" features."""
    def f(split, g, q):
        z = np.load(R / f"{prefix}_{split}.npz", allow_pickle=True)
        S = np.zeros((len(q), len(g)))
        assert pd.Index(q.id).isin(z["qid"]).all(), f"{prefix}_{split}: queries missing from qid"
        qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
        ok = (qi >= 0) & (gi >= 0)
        S[qi[ok], gi[ok]] = np.log1p(z[key][ok])
        return S
    f.fire = np.log1p(float(fire))
    return f


def src_qq(prefix, key, fire=10):
    """Symmetric log1p query-query pair counts."""
    def f(split, g, q):
        z = np.load(R / f"{prefix}_{split}.npz", allow_pickle=True)
        S = np.zeros((len(q), len(q)))
        a, b = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(q.id).get_indexer(z["gid"])
        assert pd.Index(q.id).isin(np.r_[z["qid"], z["gid"]]).all(), f"{prefix}_{split}: queries missing"
        ok = (a >= 0) & (b >= 0) & (a != b)
        v = np.log1p(z[key][ok])
        S[a[ok], b[ok]] = np.maximum(S[a[ok], b[ok]], v)
        S[b[ok], a[ok]] = np.maximum(S[b[ok], a[ok]], v)
        return S
    f.fire, f.qq = np.log1p(float(fire)), True
    return f


def src_proto(split, g, q):
    """Cosine to each identity's mean WCCN embedding, broadcast to that identity's images."""
    from global_lib import t_sqrt, t_wccn
    names, codes = np.unique(g.identity, return_inverse=True)
    Zg, Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)
    M = np.zeros((len(names), Zg.shape[1]))
    np.add.at(M, codes, Zg)
    return (Zq @ norm(M).T)[:, codes]


def src_animal(kind="lr", C="10", weight="balanced"):
    """Per-animal classifier on WCCN gallery embeddings; its class score is copied to that animal's images."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from global_lib import t_sqrt, t_wccn

    def f(split, g, q):
        Zg, Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)
        labels = g.identity.to_numpy()
        opts = dict(C=float(C), class_weight="balanced" if weight == "balanced" else None)
        if kind == "lr":
            clf = LogisticRegression(max_iter=3000, **opts).fit(Zg, labels)
            S = clf.predict_log_proba(Zq)
        else:
            clf = LinearSVC(max_iter=5000, **opts).fit(Zg, labels)
            S = clf.decision_function(Zq)
        return S[:, pd.Index(clf.classes_).get_indexer(labels)]
    f.__name__ = f"animal_{kind}_C{float(C):g}_{weight}"
    return f


def setup(tokens):
    """CLI tokens -> (source specs, tag); K=<n>, vp and r1 set the module switches."""
    global K, USE_VP, ROUND1
    K, USE_VP, ROUND1 = 15, False, False
    srcs = []
    for t in tokens:
        if t.startswith("K="):
            K = int(t[2:])
        elif t == "vp":
            USE_VP = True
        elif t == "r1":
            ROUND1 = True
        else:
            srcs.append(t)
    return srcs, "D3_" + "_".join(t.replace(":", "-").replace("=", "") for t in tokens)


def parse_source(s):
    kind, *a = s.split(":")
    return {"miewid": lambda: src_miewid, "npz": lambda: src_npz(*a), "pairs": lambda: src_pairs(*a),
            "qq": lambda: src_qq(*a), "proto": lambda: src_proto, "animal": lambda: src_animal(*a)}[kind]()


def per_id(S, codes, J):
    """Per identity: max, mean of top-2, mean, and the gallery column of the max."""
    mx, t2, mn = (np.empty((len(S), J)) for _ in range(3))
    am = np.empty((len(S), J), int)
    for j in range(J):
        c = np.flatnonzero(codes == j)
        s = S[:, c]
        k = s.argmax(1)
        mx[:, j], am[:, j], mn[:, j] = s[np.arange(len(s)), k], c[k], s.mean(1)
        t2[:, j] = np.sort(s, 1)[:, -2:].mean(1)
    return mx, t2, mn, am


def side(v):
    v = v.fillna("")
    return np.where(v.str.contains("left"), 1, np.where(v.str.contains("right"), -1, 0))


def two_hop(C, M, chunk=32, op=np.minimum):
    """th[q, j] = max over other queries q' of op(C[q, q'], M[q', j])."""
    out = np.empty(M.shape)
    C, M = C.astype(np.float32), M.astype(np.float32)
    for a in range(0, len(C), chunk):
        c = C[a:a + chunk].copy()
        np.fill_diagonal(c[:, a:a + chunk], -1)
        out[a:a + chunk] = op(c[:, :, None], M[None]).max(1)
    return out


def build(split, g, q, sources):
    """Feature rows for the top-K candidate identities per query, and per-query rows (labels if q has them)."""
    names, codes = np.unique(g.identity, return_inverse=True)
    J = len(names)
    nimg = np.bincount(codes, minlength=J)

    # viewpoint compatibility q x g: +1 same viewpoint, -1 opposite flank, 0 otherwise
    vc = (q.viewpoint.to_numpy()[:, None] == g.viewpoint.to_numpy()[None]).astype(float)
    vc -= (side(q.viewpoint)[:, None] * side(g.viewpoint)[None] == -1)
    vc_frac = per_id(vc, codes, J)[2]

    P, Qx = {}, {}  # pair-level (Q x J) and query-level features
    qq_src = [s for s in sources if getattr(s, "qq", False)]
    sources = [s for s in sources if not getattr(s, "qq", False)]
    for si, src in enumerate(sources):
        S = src(split, g, q)
        mx, t2, mn, am = per_id(S, codes, J)
        P.update({f"mx{si}": mx, f"t2{si}": t2, f"mn{si}": mn,
                  f"gap{si}": mx.max(1, keepdims=True) - mx})
        if si == 0:
            prim, vc_best, S0 = mx, np.take_along_axis(vc, am, 1), S
        elif not ROUND1:
            Qx[f"top1_{si}"] = mx.max(1)
        if hasattr(src, "fire"):
            nf = per_id((S >= src.fire).astype(float), codes, J)[2] * nimg
            P[f"nfire{si}"] = np.log1p(nf)
            Qx[f"qfire{si}"] = np.log1p((nf > 0).sum(1))

    # label-free query-query features from MiewID cosine
    Fq, Fg = norm(feats(q)), norm(feats(g))
    Mm = per_id(Fq @ Fg.T, codes, J)[0]
    C = Fq @ Fq.T
    top_m = Mm.max(1)
    Cx = C.copy()
    np.fill_diagonal(Cx, -1)
    th = two_hop(C, Mm)
    Z = linkage(squareform(1 - C, checks=False).clip(0), "average")
    cl = fcluster(Z, 1 - CLUST_T, "distance")
    csize = np.bincount(cl)[cl]
    tot = pd.DataFrame(Mm).groupby(cl).transform("sum").to_numpy()
    with np.errstate(invalid="ignore"):
        cvote = (tot - Mm) / (csize - 1)[:, None]  # mean over the other cluster members; NaN for singletons
    ctop = pd.Series(top_m).groupby(cl).transform("max").to_numpy()

    for src in qq_src:
        Sq = src(split, g, q)
        Qx["qqs1"] = Sq.max(1)
        Qx["qqs_fire"] = np.log1p((Sq >= src.fire).sum(1))
        P["ths"] = two_hop((Sq >= src.fire).astype(float), Mm, op=np.multiply)
    srt = np.sort(prim, 1)
    Qf = pd.DataFrame({
        "top1": srt[:, -1], "top2": srt[:, -2], "margin": srt[:, -1] - srt[:, -2],
        "qq1": Cx.max(1), "qq_minus_top": Cx.max(1) - top_m,
        "n_closer": np.log1p((Cx > top_m[:, None]).sum(1)),
        "th_minus_top": th.max(1) - top_m,
        "csize": np.log(csize), "ctop_minus_top": ctop - top_m,
        "vp_missing": q.viewpoint.isna().to_numpy().astype(float), **Qx,
    })

    cand = CAND(prim, split, g, q, names) if CAND else np.argsort(-prim, 1, kind="stable")[:, :K]
    qi = np.repeat(np.arange(len(q)), cand.shape[1])
    j = cand.ravel()
    pick = lambda M: M[qi, j]
    Pf = pd.DataFrame({k: pick(v) for k, v in P.items()})
    Pf["rank"] = np.tile(np.arange(cand.shape[1]), len(q))
    Pf["log_nimg"] = np.log(nimg[j])
    Pf["vc_best"], Pf["vc_frac"] = pick(vc_best), pick(vc_frac)
    Pf["th"], Pf["th_minus_mx"] = pick(th), pick(th) - pick(Mm)
    Pf["cvote"] = pick(cvote)
    if USE_VP:
        vp_features(q, g, codes, J, nimg, S0, vc, cand, pick, Pf, Qf)
    Pf = pd.concat([Pf, Qf.iloc[qi].reset_index(drop=True)], axis=1)
    Pf["qi"], Pf["j"] = qi, j
    if "label" in q:
        lab = q.label.to_numpy()
        Pf["y"] = (names[j] == lab[qi]).astype(int)
        Qf["is_new"] = (lab == NEW).astype(int)
    return dict(P=Pf, Q=Qf, names=names, prim=prim, ids=q.id.to_numpy(),
                group=q.identity.to_numpy() if "identity" in q else None,
                label=q.label.to_numpy() if "label" in q else None)


def vp_features(q, g, codes, J, nimg, S0, vc, cand, pick, Pf, Qf):
    """Viewpoint coverage features: does a candidate have an image of the query's flank (or exact viewpoint)."""
    qs, gs = side(q.viewpoint), side(g.viewpoint)
    same_vp = vc == 1
    cov = np.where(qs[:, None] != 0, qs[:, None] == gs[None], same_vp)
    n_cov = per_id(cov.astype(float), codes, J)[2] * nimg
    has = (n_cov > 0).astype(float)
    mx_cov = np.where(has > 0, per_id(np.where(cov, S0, -9.0), codes, J)[0], 0.0)
    mx_nocov = per_id(np.where(cov, -9.0, S0), codes, J)[0]
    mx_nocov = np.where(n_cov < nimg, mx_nocov, 0.0)
    Pf["vp_has_cov"], Pf["vp_n_cov"] = pick(has), np.log1p(pick(n_cov))
    Pf["vp_n_samevp"] = np.log1p(pick(per_id(same_vp.astype(float), codes, J)[2] * nimg))
    Pf["vp_mx_cov"], Pf["vp_mx_nocov"] = pick(mx_cov), pick(mx_nocov)
    Pf["vp_mx_x_uncov"] = Pf.mx0 * (1 - Pf.vp_has_cov)
    vpq = q.viewpoint.fillna("").to_numpy()
    none = (qs == 0).astype(float)
    hc = has[np.arange(len(q))[:, None], cand]
    cs = np.take_along_axis(mx_cov, cand, 1)
    Qf["vp_L"], Qf["vp_R"], Qf["vp_none"] = (qs == 1).astype(float), (qs == -1).astype(float), none
    Qf["vp_exact_flank"] = np.isin(vpq, ["left", "right"]).astype(float)
    Qf["vp_cov_frac"] = hc.mean(1)
    Qf["vp_top1_cov"] = np.where(hc.any(1), np.where(hc > 0, cs, -9).max(1), 0.0)
    Qf["vp_top1_uncov"] = Qf.top1 * (1 - hc[:, 0])
    Qf["vp_top1_x_none"], Qf["vp_margin_x_none"] = Qf.top1 * none, Qf.margin * none


TT_COLS = ["qq1", "qq_minus_top", "n_closer", "th_minus_top", "csize", "ctop_minus_top",
           "th", "th_minus_mx", "cvote", "qqs1", "qqs_fire", "ths"]


def cols(df, tt):
    drop = {"qi", "j", "y", "is_new"} | (set() if tt else set(TT_COLS))
    return [c for c in df.columns if c not in drop]


def model(kind):
    if kind == "hgb":
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                              min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    return make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))


def fit_predict(train, test, kind="lr", tt=True):
    """Fit on build() dicts in train; return (p per pair row, p_new per query) for each test dict."""
    Ptr = pd.concat([d["P"] for d in train])
    Qtr = pd.concat([d["Q"] for d in train])
    pc, qc = cols(Ptr, tt), cols(Qtr, tt)
    mp = model(kind).fit(Ptr[pc], Ptr.y)
    mq = model(kind).fit(Qtr[qc], Qtr.is_new)
    return [(mp.predict_proba(d["P"][pc])[:, 1], mq.predict_proba(d["Q"][qc])[:, 1]) for d in test]


def subset(d, m):
    """Restrict a build() dict to queries with mask m."""
    new_i = np.cumsum(m) - 1
    P = d["P"][m[d["P"].qi.to_numpy()]].copy()
    P["qi"] = new_i[P.qi.to_numpy()]
    out = dict(d, P=P, Q=d["Q"][m].reset_index(drop=True), prim=d["prim"][m], ids=d["ids"][m])
    for k in ("group", "label"):
        if d[k] is not None:
            out[k] = d[k][m]
    return out


def crossfit(d, kind="lr", tt=True, folds=5, d_train=None):
    """Out-of-fold predictions, GroupKFold over query identities; d_train optionally replaces training rows."""
    d_train = d_train or d
    p, pn = np.empty(len(d["P"])), np.empty(len(d["Q"]))
    qi = d["P"].qi.to_numpy()
    for tr, te in GroupKFold(folds).split(d["Q"], groups=d["group"]):
        mtr, mte = np.isin(np.arange(len(pn)), tr), np.isin(np.arange(len(pn)), te)
        (a, b), = fit_predict([subset(d_train, mtr)], [subset(d, mte)], kind, tt)
        p[mte[qi]], pn[mte] = a, b
    return p, pn


def rank(d, p, pn, rule="raw", pi0=0.5, pi=0.5):
    """Top-5 labels by P(label), P(new) prior-corrected from share pi0 to pi.
    raw: P(j) = p_j, P(new) = pn * odds ratio; gain: P(j) = (1 - pn') * p_j / sum(p)."""
    odds = (pi / (1 - pi)) / (pi0 / (1 - pi0))
    P = d["P"]
    nq = len(d["Q"])
    kk = int(P["rank"].max()) + 1
    M = np.zeros((nq, kk))
    M[P.qi.to_numpy(), P["rank"].to_numpy()] = p
    if rule == "gain":
        pn = adjust(pn, pi0, pi)
        M = (1 - pn)[:, None] * M / M.sum(1, keepdims=True).clip(1e-9)
    else:
        pn = pn * odds
    J = np.zeros((nq, kk), int)
    J[P.qi.to_numpy(), P["rank"].to_numpy()] = P.j.to_numpy()
    lab = np.column_stack([d["names"][J], np.full(nq, NEW)])
    sc = np.column_stack([M, pn])
    top = np.argsort(-sc, 1, kind="stable")[:, :5]
    return [list(r[t]) for r, t in zip(lab, top)]


def rank_baseline(d, t):
    sc = np.column_stack([d["prim"], np.full(len(d["prim"]), t)])
    lab = np.append(d["names"], NEW)
    return [list(lab[r]) for r in np.argsort(-sc, 1, kind="stable")[:, :5]]


def adjust(p, pi0, pi):
    """Bayes prior correction of P(new) from prior pi0 to pi."""
    a, b = p * pi / pi0, (1 - p) * (1 - pi) / (1 - pi0)
    return a / (a + b)


def em_prior(p, pi0, it=200):
    """Saerens et al. (2002) EM estimate of the share of new queries."""
    pi = pi0
    for _ in range(it):
        pi = adjust(p, pi0, pi).mean()
    return pi


def selftest():
    rng = np.random.default_rng(0)
    s = np.r_[rng.normal(1, 1, 2000), rng.normal(-1, 1, 8000)]  # 20% positives
    p = 1 / (1 + np.exp(-2 * s))  # exact posterior at prior 0.5
    assert abs(em_prior(p, 0.5) - 0.2) < 0.03, em_prior(p, 0.5)
    assert abs(adjust(np.array([0.5]), 0.5, 0.2)[0] - 0.2) < 1e-9
    C = np.array([[1, .3], [.3, 1.]]); M = np.array([[.9], [.1]])
    assert np.allclose(two_hop(C, M), [[.1], [.3]])


def qq_stats(q, g):
    Fq, Fg = norm(feats(q)), norm(feats(g))
    C = Fq @ Fq.T
    np.fill_diagonal(C, -1)
    top = (Fq @ Fg.T).max(1)
    return C.max(1).mean(), (C.max(1) - top).mean(), np.log1p((C > top[:, None]).sum(1)).mean()


def cap_stats(caps=(8, 12, 16, 24, 10**6)):
    """Query-query statistics of capped val queries vs test, used to pick V3's query cap."""
    tr, te, _, _ = load()
    for sp in SPECIES:
        print(sp, "test        qq1 / qq_minus_top / n_closer", np.round(qq_stats(te[te.species == sp], tr[tr.species == sp]), 3))
        for c in caps:
            r = []
            for seed in SEEDS:
                gal, qry = make_split(seed, **dict(V2, query_cap={s: c for s in SPECIES}))
                r.append(qq_stats(qry[qry.species == sp], gal[gal.species == sp]))
            print(sp, f"val cap {c:<7}", np.round(np.mean(r, 0), 3))


def splits(sources):
    out = {}
    for seed in SEEDS:
        gal, qry = make_split(seed, **V3)
        for sp in SPECIES:
            q = qry[qry.species == sp].reset_index(drop=True)
            out[seed, sp] = build(f"seed{seed}", gal[gal.species == sp], q, sources)
    return out


def ms(v):
    return f"{np.mean(v):.4f} ± {np.std(v):.4f}"


def share0(d):
    return (d["label"] == NEW).mean()


FULL = (("lr", False, ("raw",)), ("lr", True, ("raw", "gain")), ("hgb", True, ("raw",)))
LEAN = (("lr", False, ("raw",)), ("lr", True, ("raw",)), ("hgb", True, ("raw",)))


def main(src_names, share=None, variants=FULL):
    """Validation table, MAP@5 weighted and prior-corrected to the test new share."""
    selftest()
    share = share or NEW_SHARE_V3
    src_names, tag = setup(src_names)
    sources = [parse_source(s) for s in src_names]
    V = splits(sources)
    T_GRID = np.round(np.arange(-0.20, 1.00, 0.01), 2)  # wide: whitened scores sit lower
    rows, oof = [], {}
    for sp in SPECIES:
        ds = [V[s, sp] for s in SEEDS]
        pi = share[sp]
        # baseline: constant threshold on the primary score
        grid = np.array([[map5(rank_baseline(d, t), d["label"], pi) for t in T_GRID] for d in ds])
        tb = grid.mean(0).argmax()
        rows.append((sp, f"baseline const threshold t={T_GRID[tb]}", grid[:, tb]))
        for kind, tt, rules in variants:
            o = [crossfit(d, kind, tt) for d in ds]
            oof[sp, kind, tt] = o
            for rule in rules:
                r = [map5(rank(d, *x, rule, share0(d), pi), d["label"], pi) for d, x in zip(ds, o)]
                rows.append((sp, f"{kind} {'+tt' if tt else '   '} {rule}", r))
    print(f"\nsources: {src_names}  (MAP@5 weighted to new share {share})")
    for sp, name, r in rows:
        print(f"{sp:8s} {name:42s} {ms(r)}")
    pd.to_pickle(dict(rows=rows, oof=oof, V=V, share=share), R / f"D_val_{tag}.pkl")
    return V, oof


def shift_check(src_names, kind="lr", keep=0.6):
    """Train on a gallery thinned to `keep`, score on the full one (mimics val -> test gallery growth)."""
    sources = [parse_source(s) for s in src_names]
    rng = np.random.default_rng(1)
    for sp in SPECIES:
        r = []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            g, q = gal[gal.species == sp], qry[qry.species == sp]
            u = rng.random(len(g))
            small = g[(u < keep) | (u == pd.Series(u).groupby(g.identity.to_numpy()).transform("max").to_numpy())]
            d, ds = build(f"seed{seed}", g, q, sources), build(f"seed{seed}", small, q, sources)
            pi = NEW_SHARE_V3[sp]
            r.append(map5(rank(d, *crossfit(d, kind, True, d_train=ds), "raw", share0(d), pi), d["label"], pi))
        print(f"{sp:8s} shift check: train on {keep:.0%} gallery, score on full: {ms(r)}")


def blend_check(base="miewid", ws=(0.05, 0.1, 0.2, 0.3), key="mutual"):
    """Simple blend base + w*log1p(SIFT key) with a constant NEW threshold, for comparison."""
    src, sift = parse_source(base), src_pairs("B_rsift", key)
    T = np.round(np.arange(-0.2, 2.5, 0.01), 2)
    for sp in SPECIES:
        best = []
        for w in ws:
            G = []
            for seed in SEEDS:
                gal, qry = make_split(seed, **V3)
                g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
                S = src(f"seed{seed}", g, q) + w * sift(f"seed{seed}", g, q)
                names, codes = np.unique(g.identity, return_inverse=True)
                d = dict(prim=per_id(S, codes, len(names))[0], names=names)
                G.append([map5(rank_baseline(d, t), q.label, NEW_SHARE_V3[sp]) for t in T])
            G = np.array(G)
            j = G.mean(0).argmax()
            best.append((G[:, j].mean(), w, T[j], ms(G[:, j])))
        m, w, t, s = max(best)
        print(f"{sp:8s} blend {base} + {w}*log1p({key}), t={t}: {s}")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "--blend":
        blend_check(*(a[1:2] or ["miewid"]))
    elif a and a[0] == "--shift":
        shift_check(a[1:] or ["miewid"])
    elif a and a[0] == "--ablate":  # each argument is a space-separated source list
        for combo in a[1:]:
            main(combo.split(), variants=LEAN)
    else:
        main(a or ["miewid"])
