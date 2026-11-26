"""Stack the small consistent gains on top of sub06 and pick the best combination per species.

Extra sources: kenc (k-reciprocal against encounter means, from encounter_sources.py) and spread (SIFT inlier spread
of borderline pairs, from sift_spread.py). Extra steps: averaging logistic regression with gradient boosting, and
round 2 (features from what an out-of-fold round 1 believes about the other queries).

python experiments/final_stack.py
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
from common import NEW_SHARE_V3, SEEDS, V3, feats, make_split, map5
from encounter_sources import drop, src_kenc
from global_lib import t_sqrt, t_wccn

SUB06 = {"hyena": [0.8879, 0.9060, 0.8762, 0.8938, 0.8864], "leopard": [0.8731, 0.8778, 0.8847, 0.8520, 0.8631]}
SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]
COUNT = {"hyena": 1217, "leopard": 1574}


def src_spread(split, g, q):
    z = np.load(fusion.R / f"B_rsift_spread_{split}.npz")
    qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
    ok = (qi >= 0) & (gi >= 0)
    S = np.zeros((len(q), len(g)), np.float32)
    np.maximum.at(S, (qi[ok], gi[ok]), z["spread"][ok])
    return S


def round1(d, Cw, p, pn):
    P, Q = d["P"].copy(), d["Q"].copy()
    qi, j = P.qi.to_numpy(), P.j.to_numpy()
    M = np.zeros((len(Q), len(d["names"])), np.float32)
    M[qi, j] = p
    P["r1_min"] = fusion.two_hop(Cw, M)[qi, j]
    P["r1_mul"] = fusion.two_hop(Cw, M, op=np.multiply)[qi, j]
    Q["r1_new"] = fusion.two_hop(Cw, pn[:, None].astype(np.float32))[:, 0]
    Q["r1_new_mul"] = fusion.two_hop(Cw, pn[:, None].astype(np.float32), op=np.multiply)[:, 0]
    P = P.merge(Q[["r1_new", "r1_new_mul"]], left_on="qi", right_index=True, how="left")
    return dict(d, P=P, Q=Q)


def fit(d, avg, r2, Cw):
    if r2:
        d = round1(d, Cw, *fusion.crossfit(d, "lr", True))
    fits = [fusion.crossfit(d, k, True) for k in (("lr", "hgb") if avg else ("lr",))]
    return d, np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)


CELLS = {  # name: (dropped sources, average lr+gbm, round 2)
    "sub06": ([5, 6], False, False),
    "+avg": ([5, 6], True, False),
    "+kenc": ([6], False, False),
    "+spread": ([5], False, False),
    "+kenc+spread": ([], False, False),
    "+kenc+spread+avg": ([], True, False),
    "+kenc+spread+r2": ([], False, True),
    "+kenc+spread+r2+avg": ([], True, True),
    "+r2": ([5, 6], False, True),
    "+avg+r2": ([5, 6], True, True),
}

if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread])
    print(f"features built in {(time.time() - t0) / 60:.0f} min", flush=True)
    Cws = {}
    for seed in SEEDS:
        gal, qry = make_split(seed, **V3)
        for sp in COUNT:
            q = qry[qry.species == sp].reset_index(drop=True)
            Zq = t_wccn(feats(gal[gal.species == sp]), feats(q), gal[gal.species == sp], d=1024, lam=0.3, base=t_sqrt)[1]
            Cws[seed, sp] = Zq @ Zq.T
    res = {}
    for name, (dropped, avg, r2) in CELLS.items():
        for sp in COUNT:
            s = []
            for seed in SEEDS:
                d, p, pn = fit(drop(V[seed, sp], dropped), avg, r2, Cws[seed, sp])
                s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
            res[name, sp] = np.array(s) - SUB06[sp]
            print(f"{name:22s} {sp:8s} {np.mean(s):.4f} vs sub06 {res[name, sp].mean():+.4f}, better on "
                  f"{(res[name, sp] > 0).sum()}/5 {np.round(res[name, sp], 4).tolist()}", flush=True)
    best = {sp: max((n for n in CELLS), key=lambda n: res[n, sp].mean()) for sp in COUNT}
    w = sum(COUNT[sp] * res[best[sp], sp] for sp in COUNT) / sum(COUNT.values())
    print(f"\nbest per species: hyena {best['hyena']}, leopard {best['leopard']}")
    print(f"weighted vs sub06 {w.mean():+.4f}, better on {(w > 0).sum()}/5 seeds {np.round(w, 4).tolist()}")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
