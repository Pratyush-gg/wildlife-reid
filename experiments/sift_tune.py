"""SIFT matcher tuning on 250 seed0 queries per species -> results/B_tune_<kind>.pkl.
Usage: python experiments/sift_tune.py root|raw|mirror [fast]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

RATIOS = (0.7, 0.75, 0.8, 0.85, 0.9, 1.01)  # 1.01 = no ratio test (all NN matches)
RANSACS = {f"{m}_{t}_{r}": (m, t, r) for m in ("partial", "affine") for t in (5, 10, 20, 40) for r in (0.8, 0.9)}
RANSACS.update({f"homog_{t}_0.8": ("homog", t, 0.8) for t in (10, 20)})
_store = None


def _init(kind, ratios=RATIOS, ransacs=RANSACS):
    global _store, RATIOS, RANSACS
    RATIOS, RANSACS = ratios, ransacs
    import cv2
    cv2.setNumThreads(1)
    from sift_match import Store
    _store = Store("raw" if kind == "raw" else "root")


def _work(args):
    q, gs, mirror = args
    from sift_match import match_block
    return q, gs, match_block(_store, q, gs, RATIOS, RANSACS, mirror=mirror)


def sample_pairs(seed=0, nq=250):
    from common import NEW, feats, make_split
    from sift_match import norm, shortlist
    gal, qry = make_split(seed)
    rng = np.random.default_rng(1)
    jobs, meta = [], []
    for sp in ("hyena", "leopard"):
        g, q = gal[gal.species == sp], qry[qry.species == sp]
        q = q.iloc[rng.choice(len(q), nq, replace=False)]
        S = norm(feats(q)) @ norm(feats(g)).T
        codes = pd.factorize(g.identity)[0]
        for i in range(len(q)):
            sl = shortlist(S[i], codes)
            jobs.append((q.id.iloc[i], list(g.id.iloc[sl])))
    return jobs


if __name__ == "__main__":
    kind = sys.argv[1]
    if "fast" in sys.argv:
        from sift_run import RANSACS as R2
        RATIOS, RANSACS = (0.7, 0.75, 0.8), {f"{m}_{int(t)}_{r}": (m, t, r) for m, t, r in R2.values()}
    jobs = sample_pairs()
    jobs = [(q, gs, kind == "mirror") for q, gs in jobs]
    print(len(jobs), "queries", sum(len(j[1]) for j in jobs), "pairs")
    t = time.time()
    rows = []
    with Pool(8, _init, (kind, RATIOS, RANSACS)) as p:
        for q, gs, fs in p.imap_unordered(_work, jobs, chunksize=4):
            for g, f in zip(gs, fs):
                rows.append(dict(qid=q, gid=g, **f))
    print(f"{time.time() - t:.0f}s")
    pd.DataFrame(rows).to_pickle(f"results/B_tune_{kind}{'_fast' if 'fast' in sys.argv else ''}.pkl")
