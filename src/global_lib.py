"""MiewID transforms, identity aggregation and the evaluation loop.

A method is fn(Fg, Fq, g, q) -> (queries x gallery) scores; everything learned is fitted on the gallery only.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "2")  # leave cores for parallel SIFT jobs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

from functools import lru_cache

import numpy as np

from common import NEW, NEW_SHARE_V3, SEEDS, TEST_NEW_SHARE, V2, V3, feats, make_split, map5, rank_with_new

SPECIES = ("hyena", "leopard")
# A_SPLIT=V3 switches validation to V3 + NEW_SHARE_V3
SPLIT_KW, SHARE = (V3, NEW_SHARE_V3) if os.environ.get("A_SPLIT") == "V3" else (V2, TEST_NEW_SHARE)


def l2(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


# transforms: (Fg, Fq, g) -> (Zg, Zq), then cosine
def t_l2(Fg, Fq, g=None):
    return l2(Fg), l2(Fq)


def t_center(Fg, Fq, g=None, transductive=False):
    """L2, subtract the gallery mean (or gallery+query mean), L2 again."""
    Ag, Aq = l2(Fg), l2(Fq)
    mu = np.vstack([Ag, Aq]).mean(0) if transductive else Ag.mean(0)
    return l2(Ag - mu), l2(Aq - mu)


def t_power(Fg, Fq, g=None, a=0.5):
    """Signed power normalisation sign(x)|x|^a, then centre + L2."""
    p = lambda A: np.sign(A) * np.abs(A) ** a
    return t_center(p(Fg), p(Fq))


def pca_basis(A, d):
    """Top-d principal axes and eigenvalues of centred rows A (cached: sweeps refit the same gallery)."""
    key = (A.shape, A[0, :8].tobytes(), A[-1, -8:].tobytes(), float(A[:, 0].sum()))
    if key not in _PCA:
        if len(_PCA) > 24:
            _PCA.clear()
        ev, V = np.linalg.eigh(A.T @ A / (len(A) - 1))
        _PCA[key] = (V[:, ::-1], np.clip(ev[::-1], 0, None))
    V, ev = _PCA[key]
    return V[:, :d], ev[:d]


_PCA = {}


def t_pcaw(Fg, Fq, g=None, d=256, eps=0.0, power=0.5, base=None):
    """Centre, project on top-d PCs, divide by (eig + eps*mean eig)^power, L2. power=0 is plain PCA."""
    Ag, Aq = base(Fg, Fq) if base else (l2(Fg), l2(Fq))
    mu = Ag.mean(0)
    P, ev = pca_basis(Ag - mu, d)
    W = P / (ev + eps * ev.mean()) ** power
    return l2((Ag - mu) @ W), l2((Aq - mu) @ W)


# the other species' gallery, set by evaluate() for pooled-species fits
CTX = {}


def t_sqrt(Fg, Fq, g=None):
    return t_power(Fg, Fq, a=0.5)


def _base(Fg, Fq, g, base, pooled):
    """Base normalisation; if pooled, also map the other species' gallery for fitting."""
    Ag, Aq = base(Fg, Fq)
    ids = g.identity.to_numpy()
    if pooled:
        Fo, go = CTX["other"]
        Ao, _ = base(Fo, Fo[:1])
        return Ag, Aq, np.vstack([Ag, Ao]), np.concatenate([ids, go.identity.to_numpy()])
    return Ag, Aq, Ag, ids


def t_lda(Fg, Fq, g, shrink="auto", d=None, pre_pca=None, base=t_center, pooled=False):
    """LDA on gallery identities with shrunk within-class scatter (Ledoit-Wolf if 'auto'), then cosine."""
    Ag, Aq, At, ids = _base(Fg, Fq, g, base, pooled)
    mu = At.mean(0)
    Ag, Aq, At = Ag - mu, Aq - mu, At - mu
    if pre_pca:
        P, _ = pca_basis(At, pre_pca)
        Ag, Aq, At = Ag @ P, Aq @ P, At @ P
    W = lda_basis(At, ids, shrink, d)
    return l2(Ag @ W), l2(Aq @ W)


def lda_basis(A, ids, shrink="auto", d=None):
    """D x d LDA projection for centred rows A."""
    from scipy.linalg import eigh
    from sklearn.covariance import ledoit_wolf_shrinkage
    u, inv = np.unique(ids, return_inverse=True)
    M = _class_means(A, ids)
    R = A - M
    D = A.shape[1]
    Sw = R.T @ R / max(len(A) - len(u), 1)
    s = ledoit_wolf_shrinkage(R, assume_centered=True) if shrink == "auto" else (shrink or 0.0)
    Sw = (1 - s) * Sw + s * np.trace(Sw) / D * np.eye(D)
    Sb = M.T @ M / len(A)  # = sum_c n_c m_c m_c^T / n, since A is centred
    d = min(d or len(u) - 1, len(u) - 1, D)
    ev, V = eigh(Sb, Sw, subset_by_index=[D - d, D - 1])
    return V[:, ::-1]


def t_wccn(Fg, Fq, g, d=512, lam=0.1, base=t_center, pooled=False):
    """PCA to d dims, then whiten by the within-identity covariance Sw + lam*mean(diag)*I."""
    Ag, Aq, At, ids = _base(Fg, Fq, g, base, pooled)
    mu = At.mean(0)
    P, _ = pca_basis(At - mu, d)
    Ag, Aq, At = (Ag - mu) @ P, (Aq - mu) @ P, (At - mu) @ P
    R = At - _class_means(At, ids)
    Sw = R.T @ R / max(len(R) - len(set(ids)), 1)
    Sw += lam * np.trace(Sw) / d * np.eye(d)
    ev, V = np.linalg.eigh(Sw)
    W = V / np.sqrt(ev)
    return l2(Ag @ W), l2(Aq @ W)


def _class_means(A, ids):
    u, inv = np.unique(ids, return_inverse=True)
    M = np.zeros((len(u), A.shape[1]))
    np.add.at(M, inv, A)
    M /= np.bincount(inv)[:, None]
    return M[inv]


def cos_method(transform, **kw):
    def fn(Fg, Fq, g, q):
        Zg, Zq = transform(Fg, Fq, g, **kw)
        return Zq @ Zg.T
    return fn


# post-processing
def side(vp):
    """'L' / 'R' flank from the viewpoint string, '' if neither."""
    v = vp.fillna("").to_numpy().astype(str)
    return np.where(np.char.find(v, "left") >= 0, "L", np.where(np.char.find(v, "right") >= 0, "R", ""))


def vp_method(inner, lam=0.1):
    """Subtract lam from pairs showing opposite flanks."""
    def fn(Fg, Fq, g, q):
        S = inner(Fg, Fq, g, q)
        sq, sg = side(q.viewpoint)[:, None], side(g.viewpoint)[None, :]
        return S - lam * (((sq == "L") & (sg == "R")) | ((sq == "R") & (sg == "L")))
    return fn


def qe_method(transform, k=2, alpha=3.0, dba=0, **kw):
    """alpha query expansion over the top-k gallery images; dba > 0 first averages each gallery image
    with its top-dba same-identity neighbours."""
    def fn(Fg, Fq, g, q):
        Zg, Zq = transform(Fg, Fq, g, **kw)
        if dba:
            G = Zg @ Zg.T
            G[g.identity.to_numpy()[:, None] != g.identity.to_numpy()[None, :]] = -np.inf
            nn = np.argsort(-G, axis=1)[:, :dba + 1]  # includes itself
            w = np.clip(np.take_along_axis(G, nn, 1), 0, None) ** alpha
            w[~np.isfinite(w)] = 0
            Zg = l2(np.einsum("ij,ijd->id", w, Zg[nn]))
        S = Zq @ Zg.T
        if k:
            nn = np.argsort(-S, axis=1)[:, :k]
            w = np.clip(np.take_along_axis(S, nn, 1), 0, None) ** alpha
            Zq = l2(Zq + np.einsum("ij,ijd->id", w, Zg[nn]))
            S = Zq @ Zg.T
        return S
    return fn


def kreciprocal(Zq, Zg, k1=20, k2=6, lam=0.3):
    """k-reciprocal re-ranking (Zhong et al. 2017); returns -distance, queries x gallery."""
    Z = np.vstack([Zq, Zg]).astype(np.float32)
    nq, N = len(Zq), len(Z)
    dist = np.clip(2 - 2 * Z @ Z.T, 0, None)
    dist /= dist.max(0, keepdims=True)
    rank = np.argpartition(dist, k1 + 1, axis=1)[:, :k1 + 1]
    rank = np.take_along_axis(rank, np.argsort(np.take_along_axis(dist, rank, 1), 1), 1)
    half = int(round(k1 / 2))

    def krec(i, k):
        fwd = rank[i, :k + 1]
        return fwd[(rank[fwd, :k + 1] == i).any(1)]

    V = np.zeros((N, N), np.float32)
    for i in range(N):
        R = krec(i, k1)
        exp = R
        for c in R:
            Rc = krec(c, half)
            if len(np.intersect1d(Rc, R)) > 2 / 3 * len(Rc):
                exp = np.union1d(exp, Rc)
        w = np.exp(-dist[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(N)])
    Vq, Vg = V[:nq], V[nq:]
    # sum_j min(Vq_j, Vg_j) via the gallery-side inverted index
    inv = [np.nonzero(Vg[:, j])[0] for j in range(N)]
    mn = np.zeros((nq, len(Zg)), np.float32)
    for j in range(N):
        qi = np.nonzero(Vq[:, j])[0]
        if len(qi) and len(inv[j]):
            mn[np.ix_(qi, inv[j])] += np.minimum(Vq[qi, j][:, None], Vg[inv[j], j][None, :])
    jac = 1 - mn / (2 - mn)
    return -((1 - lam) * jac + lam * dist[:nq, nq:])


def rerank_method(transform, k1=20, k2=6, lam=0.3, **kw):
    def fn(Fg, Fq, g, q):
        Zg, Zq = transform(Fg, Fq, g, **kw)
        return kreciprocal(Zq, Zg, k1, k2, lam)
    return fn


# identity aggregation
def aggregate(S, ids, agg="max"):
    """Image -> identity scores; agg is 'max', 'mean', 'top2' or a float a (a*max + (1-a)*mean)."""
    ids = np.asarray(ids)
    names, inv = np.unique(ids, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    Ss, starts = S[:, order], np.searchsorted(inv[order], np.arange(len(names)))
    cnt = np.bincount(inv)
    mx = np.maximum.reduceat(Ss, starts, axis=1)
    mean = np.add.reduceat(Ss, starts, axis=1) / cnt
    if agg == "max":
        return mx, names
    if agg == "mean":
        return mean, names
    if agg == "top2":
        out = mx.copy()
        for j, (s, c) in enumerate(zip(starts, cnt)):
            if c > 1:
                out[:, j] = np.sort(Ss[:, s:s + c], axis=1)[:, -2:].mean(1)
        return out, names
    return agg * mx + (1 - agg) * mean, names


# evaluation
@lru_cache(maxsize=None)
def split(seed):
    gal, qry = make_split(seed, **SPLIT_KW)
    out = {}
    for sp in SPECIES:
        g, q = gal[gal.species == sp].reset_index(drop=True), qry[qry.species == sp].reset_index(drop=True)
        out[sp] = (g, q, feats(g), feats(q))
    return out


def map5_grid(Si, names, y, grid, new_share=None):
    """Vectorised map5(rank_with_new(Si, names, t), y, new_share) for every t in grid."""
    grid = np.asarray(grid, float)
    new = y == NEW
    top5 = -np.sort(-Si, axis=1)[:, :5]
    rn = 1 + (top5[new, :, None] >= grid).sum(1)
    k = ~new
    col = np.searchsorted(names, y[k])
    ok = col < len(names)
    col = np.minimum(col, len(names) - 1)
    ok &= names[col] == y[k]
    s = Si[k][np.arange(k.sum()), col]
    rk = 1 + (Si[k] > s[:, None]).sum(1)[:, None] + (grid > s[:, None])
    rk[~ok] = 99
    rr = lambda r: np.where(r <= 5, 1.0 / r, 0.0).sum(0)
    if new_share is None or not new.any() or new.all():
        return (rr(rn) + rr(rk)) / len(y)
    return new_share * rr(rn) / new.sum() + (1 - new_share) * rr(rk) / k.sum()


@lru_cache(maxsize=None)
def hard_mask(seed, sp, thr=0.7):
    """Known queries with best cosine to their own identity < thr (no near-duplicate in the gallery)."""
    g, q, Fg, Fq = split(seed)[sp]
    Si, n = aggregate(l2(Fq) @ l2(Fg).T, g.identity)
    y = q.label.to_numpy()
    k = y != NEW
    best = np.full(len(y), np.inf)
    best[k] = Si[k][np.arange(k.sum()), np.searchsorted(n, y[k])]
    return best < thr


def evaluate(fn, agg="max", species=SPECIES):
    """Per species: weighted MAP@5 at the best NEW threshold over seeds, plus closed-set and hard-query MAP@5."""
    out = {}
    for sp in species:
        runs = []
        for seed in SEEDS:
            g, q, Fg, Fq = split(seed)[sp]
            go, _, Fo, _ = split(seed)[SPECIES[1 - SPECIES.index(sp)]]
            CTX["other"] = (Fo, go)
            r = fn(Fg, Fq, g, q)
            Si, names = r if isinstance(r, tuple) else aggregate(r, g.identity, agg)
            runs.append((Si, names, q.label.to_numpy(), hard_mask(seed, sp)))
        top = np.concatenate([r[0].max(1) for r in runs])
        grid = np.unique(np.quantile(top, np.linspace(0, 1, 101)))  # quantiles: methods differ in scale
        M = np.array([map5_grid(Si, n, y, grid, SHARE[sp]) for Si, n, y, _ in runs])
        j = M.mean(0).argmax()
        closed = [map5_grid(Si[y != NEW], n, y[y != NEW], [-np.inf])[0] for Si, n, y, _ in runs]
        hard = [map5_grid(Si[h], n, y[h], [-np.inf])[0] for Si, n, y, h in runs]
        out[sp] = dict(map=M[:, j].mean(), std=M[:, j].std(), t=grid[j], closed=np.mean(closed), hard=np.mean(hard))
    return out


def fmt(name, r):
    return (f"{name:40s} " + "  ".join(f"{sp[:3]} {v['map']:.4f}+-{v['std']:.4f} cl {v['closed']:.4f} hd {v['hard']:.4f}"
                                        for sp, v in r.items()))


if __name__ == "__main__":
    # aggregate matches per_identity, map5_grid matches map5, L2 baseline gives 0.829 / 0.831
    from common import per_identity
    S = np.random.default_rng(0).random((4, 7))
    ids = ["b", "a", "b", "c", "a", "a", "c"]
    for agg in ("max", "mean"):
        a, n = aggregate(S, ids, agg)
        b, m = per_identity(S, ids, agg)
        assert (n == m).all() and np.allclose(a, b)
    g, q, Fg, Fq = split(0)["hyena"]
    Si, n = aggregate(l2(Fq) @ l2(Fg).T, g.identity)
    y = q.label.to_numpy()
    for t in (0.3, 0.5, 0.6, -np.inf):
        assert abs(map5_grid(Si, n, y, [t])[0] - map5(rank_with_new(Si, n, t), y)) < 1e-9
        assert abs(map5_grid(Si, n, y, [t], 0.3)[0] - map5(rank_with_new(Si, n, t), y, 0.3)) < 1e-9
    t2, _ = aggregate(S, ids, "top2")
    assert np.isclose(t2[0, 0], np.sort(S[0, [1, 4, 5]])[-2:].mean())
    r = evaluate(cos_method(t_l2))
    print(fmt("baseline L2 cosine, max", r))
    assert abs(r["hyena"]["map"] - 0.829) < 0.004 and abs(r["leopard"]["map"] - 0.831) < 0.004
    print("global_lib self-checks OK")
