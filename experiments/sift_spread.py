"""Spread of RANSAC inliers for borderline SIFT pairs (3-9 mutual matches), after Ayan's sift_geometry.py.

Spread = area of the convex hull of the similarity-RANSAC inliers, divided by the keypoint bounding box, taking the
smaller of the two images. Real coat matches spread over the body; chance matches bunch up.
Writes results/B_rsift_spread_<split>.npz (qid, gid, spread).

python experiments/sift_spread.py [--workers 4]
"""
import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
R = ROOT / "results"
SPLITS = [f"seed{s}" for s in range(5)] + ["test"]
_store = None


def _init():
    global _store
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    from sift_match import Store
    _store = Store("root")


def _hull(cv2, points, all_points):
    if len(points) < 3:
        return 0.0
    extent = np.maximum(np.ptp(all_points, axis=0), 1.0)
    return max(float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))), 0.0) / float(extent[0] * extent[1])


def spread(pair):
    import cv2
    from sift_match import _nn2
    qxy, qd = _store.get(pair[0])
    gxy, gd = _store.get(pair[1])
    if not len(qd) or not len(gd):
        return 0.0
    S = qd @ gd.T
    jf, s1f, s2f = _nn2(S, 1)
    jb, s1b, s2b = _nn2(S, 0)
    dist = lambda s: np.sqrt(np.maximum(2 - 2 * s, 0))
    fwd, bwd = dist(s1f) / np.maximum(dist(s2f), 1e-6) < 0.8, dist(s1b) / np.maximum(dist(s2b), 1e-6) < 0.8
    m = np.concatenate([np.column_stack([np.flatnonzero(fwd), jf[fwd]]), np.column_stack([jb[bwd], np.flatnonzero(bwd)])])
    if not len(m):
        return 0.0
    m = np.unique(m, axis=0)
    src, dst = qxy[m[:, 0]], gxy[m[:, 1]]
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=10.0, maxIters=2000)
    if M is None or inl is None or not inl.any():
        return 0.0
    inl = inl.ravel().astype(bool)
    return min(_hull(cv2, src[inl], qxy), _hull(cv2, dst[inl], gxy))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    with Pool(a.workers, _init) as pool:
        for split in SPLITS:
            z = np.load(R / f"B_rsift_wide_{split}.npz")
            keep = (z["mutual"] >= 3) & (z["mutual"] <= 9)
            qid, gid = z["qid"][keep], z["gid"][keep]
            order = np.argsort(qid, kind="stable")  # neighbouring jobs reuse the worker's image cache
            vals = np.zeros(len(qid), np.float32)
            vals[order] = pool.map(spread, list(zip(qid[order], gid[order])), chunksize=256)
            np.savez(R / f"B_rsift_spread_{split}.npz", qid=qid, gid=gid, spread=vals)
            print(split, len(qid), "pairs, mean spread", round(float(vals.mean()), 4), flush=True)
