"""Two last ideas on top of sub06, seed by seed.

agree: per-image features saying whether the scores agree on the top animal. For each score source, does its best
       candidate equal the best WCCN candidate, and how far is its value at the WCCN winner below its own best.
xflank: a second WCCN whose within-animal covariance comes only from opposite-flank differences (a left photo minus
       the mean of the same animal's right photos, and the reverse), used as an extra score.

python experiments/next_ideas.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import fusion
from common import NEW_SHARE_V3, SEEDS, feats, map5
from global_lib import l2, pca_basis, t_sqrt

SUB06 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8731, 0.8778, 0.8847, 0.8520, 0.8631]}
SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]


def side(vp):
    v = pd.Series(vp).astype(str)
    return np.where(v.str.contains("left"), 1, np.where(v.str.contains("right"), -1, 0))


def src_xflank(split, g, q, d=1024, lam=0.3):
    Ag, Aq = t_sqrt(feats(g), feats(q))
    mu = Ag.mean(0)
    P, _ = pca_basis(Ag - mu, d)
    Ag, Aq = (Ag - mu) @ P, (Aq - mu) @ P
    ids, s = g.identity.to_numpy(), side(g.viewpoint)
    R = []
    for c in np.unique(ids[s != 0]):
        L, Rt = Ag[(ids == c) & (s == 1)], Ag[(ids == c) & (s == -1)]
        if len(L) and len(Rt):
            R += [L - Rt.mean(0), Rt - L.mean(0)]
    R = np.vstack(R)
    Sw = R.T @ R / len(R)
    Sw += lam * np.trace(Sw) / d * np.eye(d)
    ev, V = np.linalg.eigh(Sw)
    W = V / np.sqrt(ev)
    return l2(Aq @ W) @ l2(Ag @ W).T


def add_agree(d):
    """Copy of d with agreement features; P rows are query-major with rank 0 = best WCCN candidate."""
    P, Q = d["P"].copy(), d["Q"].copy()
    nq, k = len(Q), int(P["rank"].max()) + 1
    cols = [c for c in P.columns if c.startswith("mx") and c != "mx0"] + [c for c in P.columns if c.startswith("nfire")]
    agree = []
    for c in cols:
        a = P[c].to_numpy().reshape(nq, k)
        Q[f"agree_{c}"] = (a.argmax(1) == 0).astype(float)
        Q[f"short_{c}"] = a[:, 0] - a.max(1)
        agree.append(Q[f"agree_{c}"])
    Q["n_agree"] = np.sum(agree, 0)
    new = [c for c in Q.columns if c.startswith(("agree_", "short_", "n_agree"))]
    P = P.merge(Q[new], left_on="qi", right_index=True, how="left")
    return dict(d, P=P, Q=Q)


def report(name, V, transform=lambda d: d):
    out = {}
    for sp in ("hyena", "leopard"):
        s = []
        for seed in SEEDS:
            d = transform(V[seed, sp])
            p, pn = fusion.crossfit(d, "lr", True)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        diff = np.array(s) - SUB06[sp]
        out[sp] = diff
        print(f"{name:22s} {sp:8s} {np.mean(s):.4f} vs sub06 {diff.mean():+.4f}, better on {(diff > 0).sum()}/5 {np.round(diff, 4).tolist()}", flush=True)
    w = (1217 * out["hyena"] + 1574 * out["leopard"]) / 2791
    print(f"{name:22s} weighted {w.mean():+.4f}, better on {(w > 0).sum()}/5", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES])
    report("check: sub06", V)
    report("1: agree", V, add_agree)
    del V
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_xflank])
    report("3: xflank", V)
    report("1 + 3", V, add_agree)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
