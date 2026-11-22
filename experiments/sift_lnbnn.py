"""HotSpotter-style LNBNN: each query keypoint votes d(nearest other identity) - d(nearest) for its
nearest neighbour's identity -> results/B_lnbnn_<species>_<split>.npz.
Usage: python experiments/sift_lnbnn.py [species] [--test | --eval]"""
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

K = 8  # neighbours searched for a different-identity normaliser
_store = None


def _init():
    global _store
    from sift_match import Store
    _store = Store("root")


def _work(job):
    q, gids, idents = job
    _, Q = _store.get(q)
    D, owner = [], []
    for k, g in enumerate(gids):
        d = _store.get(g)[1]
        D.append(d)
        owner.append(np.full(len(d), idents[k]))
    D, owner = np.concatenate(D), np.concatenate(owner)
    score = {}
    if len(Q) == 0 or len(D) <= K:
        return q, score
    for a in range(0, len(Q), 100):  # chunk query keypoints to bound memory
        S = Q[a:a + 100] @ D.T
        top = np.argpartition(-S, K, axis=1)[:, :K + 1]
        st = np.take_along_axis(S, top, 1)
        o = np.argsort(-st, axis=1)
        top, st = np.take_along_axis(top, o, 1), np.take_along_axis(st, o, 1)
        dist = np.sqrt(np.maximum(2 - 2 * st, 0))
        own = owner[top]
        other = own != own[:, :1]
        j = np.where(other.any(1), other.argmax(1), K)  # first different-identity neighbour (or the K-th)
        vote = np.maximum(dist[np.arange(len(j)), j] - dist[:, 0], 0)
        for i, v in zip(own[:, 0], vote):
            score[i] = score.get(i, 0.0) + float(v)
    return q, score


def evaluate(species="hyena"):
    """V3 MAP@5 for cos + w*lnbnn and (cos + 0.05*log1p(inliers)) + w*lnbnn."""
    from common import NEW, NEW_SHARE_V3, SEEDS, map5, rank_with_new
    import sift_eval
    from sift_eval import T_COS, base, best, ident_matrix
    sift_eval.METHOD = "rsift"  # sift_eval reads its method from argv at import
    res = {}
    for seed in SEEDS:
        q, names, C, d = base(seed, species)
        z = np.load(f"results/B_lnbnn_{species}_seed{seed}.npz")
        L = np.zeros(C.shape)
        qi = pd.Series(np.arange(len(q)), index=q.id)[z["qid"]].values
        ii = pd.Series(np.arange(len(names)), index=names)[z["ident"]].values
        L[qi, ii] = z["score"]
        P = np.maximum(C, ident_matrix(d, C.shape, d.cos.values + 0.05 * np.log1p(d.inliers.values), -np.inf))
        lab = q.label.to_numpy()
        known = lab != NEW
        for base_name, B in (("cos", C), ("pairblend", P)):
            for w in (0, 0.05, 0.1, 0.2, 0.4):
                M = B + w * L
                r = res.setdefault((base_name, w), ([], []))
                r[0].append([map5(rank_with_new(M, names, t), lab, NEW_SHARE_V3[species]) for t in T_COS])
                r[1].append(map5(rank_with_new(M[known], names, -np.inf), lab[known]))
    for (b, w), (r, cl) in res.items():
        t, m, s = best(r, T_COS)
        print(f"{species} {b} + {w}*lnbnn: t={t} MAP@5 {m:.4f} ± {s:.4f} closed {np.mean(cl):.4f}")


if __name__ == "__main__":
    from common import SEEDS, V3, load, make_split
    species = sys.argv[1] if len(sys.argv) > 1 else "hyena"
    if "--eval" in sys.argv:
        evaluate(species)
        sys.exit()
    tr, te, _, _ = load()
    ident = dict(zip(tr.id, tr.identity))
    for split in ["test"] if "--test" in sys.argv else [f"seed{s}" for s in SEEDS]:
        t = time.time()
        q = te if split == "test" else make_split(int(split[4:]), **V3)[1]
        q = set(q.id[q.species == species])
        z = np.load(f"results/B_rsift_{split}.npz")
        d = pd.DataFrame({"qid": z["qid"], "gid": z["gid"]})
        d = d[d.qid.isin(q)]
        jobs = [(qi, list(g.gid), [ident[x] for x in g.gid]) for qi, g in d.groupby("qid")]
        rows = []
        with Pool(8, _init) as p:
            for qi, sc in p.imap_unordered(_work, jobs, chunksize=4):
                rows += [(qi, i, s) for i, s in sc.items()]
        r = pd.DataFrame(rows, columns=["qid", "ident", "score"])
        np.savez(f"results/B_lnbnn_{species}_{split}.npz", qid=r.qid.values.astype("U8"),
                 ident=r.ident.values.astype("U8"), score=r.score.values.astype(np.float32))
        print(f"{split}: {len(jobs)} queries, {time.time() - t:.0f}s", flush=True)
