"""SIFT pair features for every shortlist pair of seed0..4 and test -> results/B_<METHOD>_<split>.npz.
--qq: query vs its top-QQ_K same-species queries instead. --count: only print pair counts."""
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

METHOD = "rsift"
KIND = "root"
MAIN_RATIO = 0.8
RATIOS = (0.7, 0.75, 0.8)
# affine RANSAC: homography scored about the same but was 20x slower
RANSACS = {"inliers": ("affine", 10.0, 0.8),
           "inliers_sim": ("partial", 20.0, 0.8)}
FEATS = ("matches", "matches_075", "mutual", "mutual_07", "inliers", "inliers_sim", "lnbnn", "nq", "ng")
# cached per unordered pair (a < b): lnbnn depends on direction so it is not written out
DIRECTIONAL = ("lnbnn",)
# a cache built with other matcher settings is refused
FINGERPRINT = repr((KIND, MAIN_RATIO, RATIOS, sorted(RANSACS.items()), FEATS, "ransac_iters=2000"))
WORKERS = 8
QQ_K = 50
_store = None


def _init():
    global _store
    import cv2
    cv2.setNumThreads(1)
    from sift_match import Store
    _store = Store(KIND)


def _work(job):
    from sift_match import match_block
    a, bs = job
    fs = match_block(_store, a, bs, RATIOS, RANSACS, main_ratio=MAIN_RATIO)
    out = np.zeros((len(bs), len(FEATS)), np.float32)
    for k, f in enumerate(fs):
        f = dict(f, matches=f["m0.8"], matches_075=f["m0.75"], mutual=f["mut0.8"], mutual_07=f["mut0.7"])
        out[k] = [f[c] for c in FEATS]
    return a, bs, out


def qq_pairs():
    from common import SEEDS, V3, feats, load, make_split
    from sift_match import norm
    te = load()[1]
    splits = {f"seed{s}": make_split(s, **V3)[1] for s in SEEDS}
    splits["test"] = te
    out = {}
    for name, qry in splits.items():
        parts = []
        for sp in ("hyena", "leopard"):
            q = qry[qry.species == sp]
            X = norm(feats(q))
            S = X @ X.T
            np.fill_diagonal(S, -np.inf)
            top = np.argsort(-S, axis=1)[:, :QQ_K]
            ids = q.id.to_numpy()
            parts.append(pd.DataFrame({"qid": np.repeat(ids, top.shape[1]), "gid": ids[top].ravel(),
                                       "cos": np.take_along_axis(S, top, 1).ravel().astype(np.float32)}))
        out[name] = pd.concat(parts, ignore_index=True)
    return out


def split_pairs():
    from common import SEEDS, V2, feats, load, make_split
    from sift_match import norm, shortlist
    tr, te, _, _ = load()
    splits = {f"seed{s}": make_split(s, **V2) for s in SEEDS}
    splits["test"] = (tr, te)
    out = {}
    for name, (gal, qry) in splits.items():
        parts = []
        for sp in ("hyena", "leopard"):
            g, q = gal[gal.species == sp], qry[qry.species == sp]
            S = norm(feats(q)) @ norm(feats(g)).T
            codes = pd.factorize(g.identity)[0]
            gid = g.id.to_numpy()
            for i, qi in enumerate(q.id.to_numpy()):
                sl = shortlist(S[i], codes)
                parts.append(pd.DataFrame({"qid": qi, "gid": gid[sl], "cos": S[i, sl].astype(np.float32)}))
        out[name] = pd.concat(parts, ignore_index=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    qq = "--qq" in sys.argv
    sp = qq_pairs() if qq else split_pairs()
    allp = pd.concat(sp.values())
    a = np.minimum(allp.qid.values, allp.gid.values)
    b = np.maximum(allp.qid.values, allp.gid.values)
    uniq = pd.DataFrame({"a": a, "b": b}).drop_duplicates()
    for k, v in sp.items():
        print(k, len(v), "pairs,", v.qid.nunique(), "queries")
    print("unique pairs:", len(uniq), f"({time.time() - t0:.0f}s)")
    if "--count" in sys.argv:
        sys.exit()

    cache_f = f"results/B_{METHOD}_paircache.npz"
    keys, vals = [], []
    if os.path.exists(cache_f):
        z = np.load(cache_f)
        assert str(z["fingerprint"]) == FINGERPRINT, "pair cache was built with other matcher settings"
        keys = list(zip(z["a"], z["b"]))
        vals = [z["F"]]
    done = set(keys)
    todo = uniq[[(x, y) not in done for x, y in zip(uniq.a, uniq.b)]]
    jobs = [(x, list(g.b)) for x, g in todo.groupby("a")]
    print("to compute:", len(todo), "pairs in", len(jobs), "jobs")
    if jobs:
        t = time.time()
        n = 0
        new_k, new_v = [], []
        with Pool(WORKERS, _init) as p:
            for x, bs, F in p.imap_unordered(_work, jobs, chunksize=2):
                new_k += [(x, y) for y in bs]
                new_v.append(F)
                n += len(bs)
                if len(new_v) % 500 == 0:
                    el = time.time() - t
                    print(f"  {n}/{len(todo)} pairs, {el:.0f}s, eta {el / n * (len(todo) - n):.0f}s", flush=True)
        keys += new_k
        vals += new_v
        F = np.concatenate(vals)
        np.savez(cache_f, a=np.array([k[0] for k in keys]), b=np.array([k[1] for k in keys]), F=F,
                 fingerprint=FINGERPRINT)
        print(f"matched in {time.time() - t:.0f}s")
    F = np.concatenate(vals)
    idx = pd.Series(np.arange(len(keys)), index=pd.MultiIndex.from_tuples(keys))
    for name, df in sp.items():
        a = np.minimum(df.qid.values, df.gid.values)
        b = np.maximum(df.qid.values, df.gid.values)
        r = idx.reindex(pd.MultiIndex.from_arrays([a, b])).to_numpy()
        assert not np.isnan(r.astype(float)).any()
        arrs = {c: F[r.astype(int), j] for j, c in enumerate(FEATS) if c not in DIRECTIONAL}
        rev = df.qid.values != a  # stored as (gallery, query): swap the counts back
        arrs["nq"], arrs["ng"] = np.where(rev, arrs["ng"], arrs["nq"]), np.where(rev, arrs["nq"], arrs["ng"])
        np.savez(f"results/B_{METHOD}_{'qq_' if qq else ''}{name}.npz", qid=df.qid.values.astype("U8"), gid=df.gid.values.astype("U8"), cos=df.cos.values, **arrs)
        print("wrote", name, len(df))
    print(f"total {time.time() - t0:.0f}s")
