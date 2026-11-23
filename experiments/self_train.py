"""Round 2 of the fusion: add what round 1 believes about the other test images.

For each pair (query q, animal j) we add how similar q is (WCCN cosine) to another query that round 1
thinks is animal j, and for each query how similar it is to another query that round 1 thinks is new.
On validation, round 1 is cross-fitted, so a query's own label never reaches its features.

python experiments/self_train.py [extra sources...]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore")

import fusion
from common import NEW_SHARE_V3, SEEDS, V3, feats, make_split, map5
from global_lib import t_sqrt, t_wccn

SOURCES = ["npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers", "proto", "animal:lr:10:balanced"]


def query_cos(g, q):
    _, Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)
    return Zq @ Zq.T


def add_round1(d, Cw, p, pn):
    """Copy of d with round-2 features built from round-1 probabilities p (pairs) and pn (new)."""
    P, Q = d["P"].copy(), d["Q"].copy()
    qi, j = P.qi.to_numpy(), P.j.to_numpy()
    M = np.zeros((len(Q), len(d["names"])), np.float32)
    M[qi, j] = p
    P["r1_min"] = fusion.two_hop(Cw, M)[qi, j]
    P["r1_mul"] = fusion.two_hop(Cw, M, op=np.multiply)[qi, j]
    Q["r1_new"] = fusion.two_hop(Cw, pn[:, None].astype(np.float32))[:, 0]
    Q["r1_new_mul"] = fusion.two_hop(Cw, pn[:, None].astype(np.float32), op=np.multiply)[:, 0]
    P = P.merge(Q[["r1_new", "r1_new_mul"]], left_on="qi", right_index=True, how="left", suffixes=("", "_q"))
    return dict(d, P=P, Q=Q)


def score(d, p, pn, sp):
    return map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES + sys.argv[1:]])
    for sp in ("hyena", "leopard"):
        r1, r2 = [], []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            Cw = query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True))
            d = V[seed, sp]
            p, pn = fusion.crossfit(d, "lr", True)
            d2 = add_round1(d, Cw, p, pn)
            r1.append(score(d, p, pn, sp))
            r2.append(score(d2, *fusion.crossfit(d2, "lr", True), sp))
        diff = np.array(r2) - r1
        print(f"{sp}: round 1 {np.mean(r1):.4f}, round 2 {np.mean(r2):.4f}, gain {diff.mean():+.4f}, "
              f"better on {(diff > 0).sum()}/5 seeds {np.round(diff, 4)}", flush=True)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
