"""Learned pair model: gradient boosting decides "same animal?" from two WCCN vectors.

Trained per split on gallery pairs only: each gallery photo with its 20 nearest gallery photos (WCCN cosine),
skipping near-copies (raw MiewID cosine > 0.85) so training pairs look like new encounters.
Features: elementwise product and absolute difference of the 128-d PCA of WCCN, plus both cosines.
Each query is scored against its top 150 gallery photos by WCCN; other pairs get 0.

python experiments/pair_model.py          sub06 sources plus the pair model, seed by seed
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier

import fusion
from common import NEW_SHARE_V3, SEEDS, feats, map5
from global_lib import t_sqrt, t_wccn

SUB06 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8731, 0.8778, 0.8847, 0.8520, 0.8631]}
SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]


def l2(A):
    return (A / np.linalg.norm(A, axis=1, keepdims=True)).astype(np.float32)


def top(S, k):
    return np.argpartition(-S, k, axis=1)[:, :k]


def pair_x(Pa, Pb, Za, Zb, Ra, Rb):
    return np.hstack([Pa * Pb, np.abs(Pa - Pb), (Za * Zb).sum(1, keepdims=True), (Ra * Rb).sum(1, keepdims=True)])


def src_pair(split, g, q, nn=20, short=150, copy=0.85):
    Zg, Zq = (l2(z) for z in t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt))
    Rg, Rq = l2(feats(g)), l2(feats(q))
    pca = PCA(128, random_state=0).fit(Zg)
    Pg, Pq = pca.transform(Zg).astype(np.float32), pca.transform(Zq).astype(np.float32)

    S = Zg @ Zg.T
    S[(Rg @ Rg.T) > copy] = -9  # near-copies and self
    a = np.repeat(np.arange(len(g)), nn)
    b = top(S, nn).ravel()
    ids = g.identity.to_numpy()
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(pair_x(Pg[a], Pg[b], Zg[a], Zg[b], Rg[a], Rg[b]), ids[a] == ids[b])

    out = np.zeros((len(q), len(g)), np.float32)
    cand = top(Zq @ Zg.T, min(short, len(g) - 1))
    qi, gi = np.repeat(np.arange(len(q)), cand.shape[1]), cand.ravel()
    out[qi, gi] = clf.predict_proba(pair_x(Pq[qi], Pg[gi], Zq[qi], Zg[gi], Rq[qi], Rg[gi]))[:, 1]
    return out


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_pair])
    for sp in ("hyena", "leopard"):
        s = []
        for seed in SEEDS:
            d = V[seed, sp]
            p, pn = fusion.crossfit(d, "lr", True)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        diff = np.array(s) - SUB06[sp]
        print(f"{sp}: {np.mean(s):.4f} vs sub06 {diff.mean():+.4f}, better on {(diff > 0).sum()}/5 seeds {np.round(diff, 4)}", flush=True)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
