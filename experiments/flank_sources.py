"""Three flank-aware sources on top of sub06, from one feature build.

flankclf:  logistic regression on (animal, flank) sub-classes of WCCN vectors; an animal's score is its best sub-class.
sameflank: WCCN whose within-animal covariance is measured inside (animal, flank) groups.
krr:       RBF kernel ridge regression from WCCN vectors to class-balanced one-hot animal labels.

python experiments/flank_sources.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression

import fusion
from common import NEW_SHARE_V3, SEEDS, feats, map5
from global_lib import t_sqrt, t_wccn

SUB06 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8731, 0.8778, 0.8847, 0.8520, 0.8631]}
SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]


def flank(vp):
    v = pd.Series(vp).astype(str).to_numpy()
    return np.where(pd.Series(v).str.contains("left"), "L", np.where(pd.Series(v).str.contains("right"), "R", "O"))


def wccn(g, q, ids=None):
    g2 = g if ids is None else g.assign(identity=ids)
    return t_wccn(feats(g), feats(q), g2, d=1024, lam=0.3, base=t_sqrt)


def src_flankclf(split, g, q):
    Zg, Zq = wccn(g, q)
    ids = g.identity.to_numpy()
    sub = np.char.add(np.char.add(ids.astype(str), "|"), flank(g.viewpoint).astype(str))
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=3000).fit(Zg, sub)
    owner = pd.Series(clf.classes_).str.rsplit("|", n=1).str[0].to_numpy()
    S = pd.DataFrame(clf.predict_log_proba(Zq).T).groupby(owner).max()
    return S.loc[ids].to_numpy().T


def src_sameflank(split, g, q):
    ids = (g.identity.astype(str) + "|" + flank(g.viewpoint)).to_numpy()
    Zg, Zq = wccn(g, q, ids)
    return Zq @ Zg.T


def src_krr(split, g, q, gamma=2.0, lam=1.0):
    Zg, Zq = wccn(g, q)
    names, codes = np.unique(g.identity, return_inverse=True)
    Y = np.zeros((len(g), len(names)))
    Y[np.arange(len(g)), codes] = 1.0 / np.sqrt(np.bincount(codes)[codes])
    K = np.exp(-gamma * (2 - 2 * Zg @ Zg.T))
    A = solve(K + lam * np.eye(len(g)), Y, assume_a="pos")
    return (np.exp(-gamma * (2 - 2 * Zq @ Zg.T)) @ A)[:, codes]


def drop(d, sources):
    """d without the features of the given source indices."""
    bad = lambda c: any(c in (f"mx{s}", f"t2{s}", f"mn{s}", f"gap{s}", f"top1_{s}", f"nfire{s}", f"qfire{s}") for s in sources)
    P = d["P"][[c for c in d["P"].columns if not bad(c)]]
    Q = d["Q"][[c for c in d["Q"].columns if not bad(c)]]
    return dict(d, P=P, Q=Q)


def report(name, V, dropped):
    out = {}
    for sp in ("hyena", "leopard"):
        s = []
        for seed in SEEDS:
            d = drop(V[seed, sp], dropped)
            p, pn = fusion.crossfit(d, "lr", True)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        out[sp] = np.array(s) - SUB06[sp]
        print(f"{name:26s} {sp:8s} {np.mean(s):.4f} vs sub06 {out[sp].mean():+.4f}, better on {(out[sp] > 0).sum()}/5 {np.round(out[sp], 4).tolist()}", flush=True)
    w = (1217 * out["hyena"] + 1574 * out["leopard"]) / 2791
    print(f"{name:26s} weighted {w.mean():+.4f}, better on {(w > 0).sum()}/5", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_flankclf, src_sameflank, src_krr])
    print(f"features built in {(time.time() - t0) / 60:.0f} min", flush=True)
    report("check: sub06", V, [5, 6, 7])
    report("+ flank classifier", V, [6, 7])
    report("flank clf replaces clf", V, [4, 6, 7])
    report("+ same-flank WCCN", V, [5, 7])
    report("+ kernel ridge", V, [5, 6])
    report("+ all three", V, [])
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
