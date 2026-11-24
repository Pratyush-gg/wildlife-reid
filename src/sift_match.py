"""SIFT matching and RANSAC verification on the provided keypoints; run as a script to pack them."""
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PK = ROOT / "results" / "B_packed"
MAXK = 500  # max keypoints per image (spec)


def pack():
    """Pack all SIFT arrays into memory-mappable .npy files for fast worker access."""
    from common import load, sift
    tr, te, _, _ = load()
    ids = np.concatenate([tr.id.to_numpy(), te.id.to_numpy()])
    n = np.array([len(sift(i)[0]) for i in ids])
    off = np.concatenate([[0], np.cumsum(n)])
    desc = np.zeros((off[-1], 128), np.uint8)
    xy = np.zeros((off[-1], 2), np.float32)
    for k, i in enumerate(ids):
        a, d = sift(i)
        xy[off[k]:off[k + 1]] = a
        desc[off[k]:off[k + 1]] = d
    PK.mkdir(parents=True, exist_ok=True)
    np.save(PK / "desc.npy", desc)
    np.save(PK / "xy.npy", xy)
    np.save(PK / "off.npy", off)
    np.save(PK / "ids.npy", ids.astype("U16"))
    print("packed", len(ids), "images,", off[-1], "keypoints")


def prep(d, kind="root"):
    """uint8 SIFT -> unit-norm float32: 'root' = RootSIFT, 'raw' = L2-normalised."""
    d = d.astype(np.float32)
    if kind == "root":
        d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-7))
    else:
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-7)
    return d


# descriptor index = (row*4 + col)*8 + ori; mirroring flips rows and negates the orientation bin
_r, _c, _o = np.meshgrid(np.arange(4), np.arange(4), np.arange(8), indexing="ij")
MIRROR_PERM = (((3 - _r) * 4 + _c) * 8 + (-_o) % 8).ravel()


class Store:
    def __init__(self, kind="root", max_cached=4000):
        self.desc = np.load(PK / "desc.npy", mmap_mode="r")
        self.xy = np.load(PK / "xy.npy", mmap_mode="r")
        self.off = np.load(PK / "off.npy")
        self.pos = {i: k for k, i in enumerate(np.load(PK / "ids.npy"))}
        self.kind = kind
        self.max_cached = max_cached
        self._c = {}

    def get(self, i):
        if i not in self._c:
            if len(self._c) > self.max_cached:
                self._c.clear()
            k = self.pos[i]
            a, b = self.off[k], self.off[k + 1]
            self._c[i] = (np.array(self.xy[a:b]), prep(np.array(self.desc[a:b]), self.kind))
        return self._c[i]


DEFAULT = dict(ratio=0.8, model="partial", thr=15.0, mirror=False)
RANSAC_ITERS = 2000


def ransac(src, dst, model, thr):
    """RANSAC inlier count of a model mapping src->dst."""
    import cv2
    need = {"partial": 2, "affine": 3, "homog": 4}[model]
    if len(src) < need + 1:
        return 0
    if model == "partial":  # similarity: rotation + uniform scale + translation (4 dof)
        M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thr,
                                             maxIters=RANSAC_ITERS)
    elif model == "affine":  # 6 dof
        M, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=thr, maxIters=RANSAC_ITERS)
    else:  # homography, 8 dof
        M, inl = cv2.findHomography(src, dst, cv2.RANSAC, thr, maxIters=RANSAC_ITERS)
    return 0 if inl is None else int(inl.sum())


def _nn2(S, axis):
    """Best index, best sim, second-best sim along axis of a (padded) similarity block."""
    j = S.argmax(axis)
    if S.shape[axis] < 2:
        s1 = S.max(axis)
        return j, s1, np.zeros_like(s1)
    idx = (np.arange(len(j)), j) if axis == 1 else (j, np.arange(len(j)))
    s1 = S[idx].copy()
    S[idx] = -2.0  # hide the best match to read the second best (faster than partition)
    s2 = S.max(axis)
    S[idx] = s1
    return j, s1, s2


def _dist(s):
    return np.sqrt(np.maximum(2.0 - 2.0 * s, 0.0))


def pair_feats(S, qxy, gxy, ratios, ransacs, main_ratio):
    """Feature dict for one pair; matches are the union of forward and backward ratio-test matches."""
    nq, ng = S.shape
    out = {}
    if nq == 0 or ng == 0:
        out.update({f"m{r}": 0 for r in ratios})
        out.update({f"mut{r}": 0 for r in ratios})
        out.update({k: 0 for k in ransacs})
        out["lnbnn"] = 0.0
        return out
    jf, s1f, s2f = _nn2(S, 1)
    jb, s1b, s2b = _nn2(S, 0)
    if ng == 1:
        s2f = np.zeros_like(s1f)
    if nq == 1:
        s2b = np.zeros_like(s1b)
    rf = _dist(s1f) / np.maximum(_dist(s2f), 1e-6)
    rb = _dist(s1b) / np.maximum(_dist(s2b), 1e-6)
    mutual_f = jb[jf] == np.arange(nq)
    out["lnbnn"] = float(np.maximum(_dist(s2f) - _dist(s1f), 0).sum())
    keep = {}
    for r in ratios:
        f = rf < r
        b = rb < r
        pairs = set(zip(np.where(f)[0], jf[f])) | set(zip(jb[b], np.where(b)[0]))
        out[f"m{r}"] = len(pairs)
        out[f"mut{r}"] = int((f & mutual_f & (rb[jf] < r)).sum())
        keep[r] = pairs
    for name, spec in ransacs.items():
        model, thr = spec[:2]
        pairs = keep[spec[2] if len(spec) > 2 else main_ratio]
        if pairs:
            p = np.array(sorted(pairs))
            out[name] = ransac(qxy[p[:, 0]], gxy[p[:, 1]], model, thr)
        else:
            out[name] = 0
    return out


def match_block(store, q, gs, ratios=(0.8,), ransacs=None, main_ratio=0.8, mirror=False):
    """Feature dicts for query image q vs each gallery image in gs."""
    ransacs = ransacs or {"inliers": (DEFAULT["model"], DEFAULT["thr"])}
    qxy, qd = store.get(q)
    if mirror:
        qd = qd[:, MIRROR_PERM]
        qxy = qxy * np.array([-1, 1], np.float32)
    res = []
    for g in gs:
        gxy, gd = store.get(g)
        S = qd @ gd.T
        f = pair_feats(S, qxy, gxy, ratios, ransacs, main_ratio)
        f["nq"], f["ng"] = len(qd), len(gd)
        res.append(f)
    return res


SL_N, SL_M, SL_C = 100, 100, 3


def shortlist(s, codes, N=SL_N, M=SL_M, C=SL_C):
    """Gallery indices: the top-N images plus the top-C images of each of the top-M identities."""
    o = np.argsort(-s, kind="stable")
    c = codes[o]
    _, fi = np.unique(c, return_index=True)
    top_ids = c[np.sort(fi)][:M]
    so = np.argsort(c, kind="stable")
    cs = c[so]
    start = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
    within = np.empty(len(o), int)
    within[so] = np.arange(len(o)) - np.repeat(start, np.diff(np.r_[start, len(o)]))
    sel = (np.arange(len(o)) < N) | (np.isin(c, top_ids) & (within < C))
    return o[sel]


def norm(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


if __name__ == "__main__":
    pack()
