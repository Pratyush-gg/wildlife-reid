"""Encounter-aware and quality ideas on top of sub06, from one feature build.

kenc:   k-reciprocal re-ranking against one mean WCCN vector per gallery encounter (photos of an animal linked by
        MiewID cosine > 0.85), so an animal with many burst photos counts once per encounter.
ebwccn: WCCN whose within-animal covariance weights each photo by 1 / encounter size, each animal summing to 1.
taulr:  the per-animal classifier with tau-normalised weights (w / |w|^0.5, no intercept), so animals with many
        photos don't get larger scores just from larger weight vectors.
quality: log of the raw MiewID vector length (a quality signal) and its product with the top WCCN score.

python experiments/encounter_sources.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

from sklearn.linear_model import LogisticRegression

import fusion
from common import NEW_SHARE_V3, SEEDS, _encounters, feats, map5
from global_lib import kreciprocal, l2, pca_basis, t_sqrt, t_wccn

SUB06 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8731, 0.8778, 0.8847, 0.8520, 0.8631]}
SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]


def wccn(g, q):
    return t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)


def src_kenc(split, g, q):
    Zg, Zq = wccn(g, q)
    enc = _encounters(g, 0.85)
    names, codes = np.unique(enc, return_inverse=True)
    M = np.zeros((len(names), Zg.shape[1]))
    np.add.at(M, codes, Zg)
    return kreciprocal(Zq, l2(M), k1=6, k2=2, lam=0.3)[:, codes]


def src_ebwccn(split, g, q, d=1024, lam=0.3):
    Ag, Aq = t_sqrt(feats(g), feats(q))
    mu = Ag.mean(0)
    P, _ = pca_basis(Ag - mu, d)
    Ag, Aq = (Ag - mu) @ P, (Aq - mu) @ P
    ids, enc = g.identity.to_numpy(), _encounters(g, 0.85)
    w = 1.0 / pd.Series(enc).map(pd.Series(enc).value_counts()).to_numpy()
    w /= pd.Series(w).groupby(ids).transform("sum").to_numpy()
    means = pd.DataFrame(Ag * w[:, None]).groupby(ids).transform("sum").to_numpy()
    R = (Ag - means) * np.sqrt(w)[:, None]
    Sw = R.T @ R / w.sum()
    Sw += lam * np.trace(Sw) / d * np.eye(d)
    ev, V = np.linalg.eigh(Sw)
    W = V / np.sqrt(ev)
    return l2(Aq @ W) @ l2(Ag @ W).T


def src_taulr(split, g, q, tau=0.5):
    Zg, Zq = wccn(g, q)
    labels = g.identity.to_numpy()
    clf = LogisticRegression(C=10, class_weight="balanced", max_iter=3000).fit(Zg, labels)
    W = clf.coef_ / np.linalg.norm(clf.coef_, axis=1, keepdims=True) ** tau
    return (Zq @ W.T)[:, pd.Index(clf.classes_).get_indexer(labels)]


def drop(d, sources, quality=False):
    bad = lambda c: any(c in (f"mx{s}", f"t2{s}", f"mn{s}", f"gap{s}", f"top1_{s}", f"nfire{s}", f"qfire{s}") for s in sources)
    P = d["P"][[c for c in d["P"].columns if not bad(c)]].copy()
    Q = d["Q"][[c for c in d["Q"].columns if not bad(c)]].copy()
    if quality:
        Q["qnorm"] = np.log(np.linalg.norm(feats(pd.DataFrame({"id": d["ids"]})), axis=1))
        Q["qnorm_x_top1"] = Q.qnorm * Q.top1
        P = P.merge(Q[["qnorm", "qnorm_x_top1"]], left_on="qi", right_index=True, how="left")
    return dict(d, P=P, Q=Q)


def report(name, V, dropped, quality=False):
    out = {}
    for sp in ("hyena", "leopard"):
        s = []
        for seed in SEEDS:
            d = drop(V[seed, sp], dropped, quality)
            p, pn = fusion.crossfit(d, "lr", True)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        out[sp] = np.array(s) - SUB06[sp]
        print(f"{name:26s} {sp:8s} {np.mean(s):.4f} vs sub06 {out[sp].mean():+.4f}, better on {(out[sp] > 0).sum()}/5 {np.round(out[sp], 4).tolist()}", flush=True)
    w = (1217 * out["hyena"] + 1574 * out["leopard"]) / 2791
    print(f"{name:26s} weighted {w.mean():+.4f}, better on {(w > 0).sum()}/5", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_ebwccn, src_taulr])
    print(f"features built in {(time.time() - t0) / 60:.0f} min", flush=True)
    report("check: sub06", V, [5, 6, 7])
    report("+ quality", V, [5, 6, 7], quality=True)
    report("+ encounter k-reciprocal", V, [6, 7])
    report("+ encounter-balanced WCCN", V, [5, 7])
    report("+ tau-normalised clf", V, [5, 6])
    report("tau clf replaces clf", V, [4, 5, 6])
    report("+ all four", V, [], quality=True)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
