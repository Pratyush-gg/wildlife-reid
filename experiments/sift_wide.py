"""More SIFT pairs: the best C photos of each of the top W animals by WCCN score (leopards by default).

python experiments/sift_wide.py [--workers 4] [--W 30] [--C 20]   match the new pairs, write results/B_rsift_wide_<split>.npz
python experiments/sift_wide.py --count                            only count the new pairs
python experiments/sift_wide.py --eval                             sub05 with the wide SIFT counts, seed by seed
--species hyena leopard --out B_rsift_wide2                          both species (all photos of top hyena animals), new name
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import SEEDS, V3, NEW_SHARE_V3, feats, load, make_split, map5

R = Path(__file__).resolve().parents[1] / "results"
CACHE = R / "B_rsift_paircache.npz"
SUB05 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8672, 0.8750, 0.8834, 0.8492, 0.8573]}


def wide_pairs(W, C, species=("leopard",)):
    """Old shortlist pairs of every split plus the new pairs for the given species."""
    from fusion import _index
    from sift_match import norm, shortlist
    tr, te = load()[:2]
    out = {}
    for name in [f"seed{s}" for s in SEEDS] + ["test"]:
        gal, qry = (tr, te) if name == "test" else make_split(int(name[4:]), **V3)
        z = np.load(R / f"A_best_{name}.npz", allow_pickle=True)
        old = np.load(R / f"B_rsift_{name}.npz", allow_pickle=True)
        parts = [pd.DataFrame({k: old[k] for k in ("qid", "gid", "cos")})]
        for sp in species:
            g, q = gal[gal.species == sp], qry[qry.species == sp]
            S = z[f"{sp}_S"][_index(z[f"{sp}_qid"], q.id)][:, _index(z[f"{sp}_gid"], g.id)]
            codes = pd.factorize(g.identity)[0]
            rows = [shortlist(s, codes, N=0, M=W, C=C[sp]) for s in S]
            qi = np.repeat(np.arange(len(q)), [len(r) for r in rows])
            gi = np.concatenate(rows)
            cos = np.einsum("ij,ij->i", norm(feats(q))[qi], norm(feats(g))[gi]).astype(np.float32)
            parts.append(pd.DataFrame({"qid": q.id.to_numpy()[qi], "gid": g.id.to_numpy()[gi], "cos": cos}))
        out[name] = pd.concat(parts).drop_duplicates(["qid", "gid"], ignore_index=True)
        old = parts[0]
        print(f"{name}: {len(old)} old pairs, {len(out[name]) - len(old)} new", flush=True)
    return out


def ordered(df):
    q, g = df.qid.to_numpy(), df.gid.to_numpy()
    return np.where(q < g, q, g), np.where(q < g, g, q)


def match(pairs, workers, count_only=False):
    """Match the pairs that are not in the cache yet and append them to it."""
    from sift_run import FINGERPRINT, _init, _work
    ab = [ordered(df) for df in pairs.values()]
    keys = pd.DataFrame({"a": np.concatenate([x[0] for x in ab]), "b": np.concatenate([x[1] for x in ab])}).drop_duplicates()
    with np.load(CACHE) as z:  # closed again, so Windows lets us replace the file below
        assert str(z["fingerprint"]) == FINGERPRINT, "pair cache was built with other matcher settings"
        ca, cb, F = z["a"], z["b"], z["F"]
    todo = keys[pd.MultiIndex.from_arrays([ca, cb]).get_indexer(pd.MultiIndex.from_arrays([keys.a, keys.b])) < 0]
    jobs = [(x, list(g.b)) for x, g in todo.groupby("a")]
    print(f"to match: {len(todo)} pairs in {len(jobs)} jobs", flush=True)
    if count_only or not jobs:
        return ca, cb, F
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    na, nb, nF, t = [], [], [], time.time()
    with Pool(workers, _init) as p:
        for x, bs, f in p.imap_unordered(_work, jobs, chunksize=2):
            na += [x] * len(bs)
            nb += bs
            nF.append(f)
            if len(nF) % 500 == 0:
                el = time.time() - t
                print(f"  {len(na)}/{len(todo)} pairs, {el / 60:.0f} min, eta {el / len(na) * (len(todo) - len(na)) / 60:.0f} min", flush=True)
    ca, cb = np.r_[ca, np.array(na, "U8")], np.r_[cb, np.array(nb, "U8")]
    F = np.concatenate([F] + nF)
    tmp = R / "B_rsift_paircache.tmp.npz"
    np.savez(tmp, a=ca, b=cb, F=F, fingerprint=FINGERPRINT)
    os.replace(tmp, CACHE)
    print(f"matched in {(time.time() - t) / 60:.0f} min, cache now {len(ca)} pairs", flush=True)
    return ca, cb, F


def write(pairs, ca, cb, F, prefix="B_rsift_wide"):
    from sift_run import DIRECTIONAL, FEATS
    index = pd.MultiIndex.from_arrays([ca, cb])
    for name, df in pairs.items():
        a, b = ordered(df)
        r = index.get_indexer(pd.MultiIndex.from_arrays([a, b]))
        assert (r >= 0).all(), f"{name}: pairs missing from the cache"
        arrs = {c: F[r, j] for j, c in enumerate(FEATS) if c not in DIRECTIONAL}
        rev = df.qid.to_numpy() != a  # cache stores (gallery, query): swap the per-image counts back
        arrs["nq"], arrs["ng"] = np.where(rev, arrs["ng"], arrs["nq"]), np.where(rev, arrs["nq"], arrs["ng"])
        np.savez(R / f"{prefix}_{name}.npz", qid=df.qid.to_numpy().astype("U8"), gid=df.gid.to_numpy().astype("U8"),
                 cos=df.cos.to_numpy(np.float32), **arrs)
        print("wrote", name, len(df))


def evaluate(prefix="B_rsift_wide"):
    import fusion
    fusion.setup(["K=30"])
    names = ["npz:A_best", f"pairs:{prefix}:mutual", f"pairs:{prefix}:inliers", "proto", "animal:lr:10:balanced"]
    V = fusion.splits([fusion.parse_source(s) for s in names])
    for sp in ("hyena", "leopard"):
        s = []
        for seed in SEEDS:
            d = V[seed, sp]
            p, pn = fusion.crossfit(d, "lr", True)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        diff = np.array(s) - SUB05[sp]
        print(f"{sp}: {np.mean(s):.4f}, vs sub05 {diff.mean():+.4f}, better on {(diff > 0).sum()}/5 seeds {np.round(diff, 4)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--W", type=int, default=30)
    ap.add_argument("--C", type=int, default=20, help="photos per leopard candidate")
    ap.add_argument("--C-hyena", type=int, default=1000, help="photos per hyena candidate (1000 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--species", nargs="+", default=["leopard"])
    ap.add_argument("--out", default="B_rsift_wide")
    a = ap.parse_args()
    if a.eval:
        evaluate(a.out)
    else:
        pairs = wide_pairs(a.W, {"leopard": a.C, "hyena": a.C_hyena}, a.species)
        cache = match(pairs, a.workers, a.count)
        if not a.count:
            write(pairs, *cache, prefix=a.out)
