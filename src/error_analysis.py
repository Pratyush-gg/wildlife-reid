"""Break down where the fusion model loses MAP@5, from its saved out-of-fold val predictions."""
import sys

import numpy as np
import pandas as pd

from common import NEW, NEW_SHARE_V3, SEEDS
from fusion import R, rank, share0

TAG = sys.argv[1] if len(sys.argv) > 1 else "D3_npz-A_best_pairs-B_rsift-mutual_pairs-B_rsift-inliers"
z = pd.read_pickle(R / f"D_val_{TAG}.pkl")
V, oof = z["V"], z["oof"]

for sp in ("hyena", "leopard"):
    pi = NEW_SHARE_V3[sp]
    rows = []
    for si, seed in enumerate(SEEDS):
        d = V[seed, sp]
        preds = rank(d, *oof[sp, "lr", True][si], "raw", share0(d), pi)
        P = d["P"]
        cand = pd.Series(d["names"][P.j.to_numpy()]).groupby(P.qi.to_numpy()).agg(set)
        for i, (p, t) in enumerate(zip(preds, d["label"])):
            k = p.index(t) + 1 if t in p else 0
            if t == NEW:
                cat = "new: NEW @1" if k == 1 else ("new: NEW @2-5" if k else "new: NEW missing")
            elif k == 1:
                cat = "known: @1"
            elif t not in cand[i]:
                cat = "known: not in candidates"
            elif k and NEW in p[:k - 1]:
                cat = "known: @2-5, NEW above it" if p[0] == NEW else "known: @2-5, wrong id first"
            elif k:
                cat = "known: @2-5, wrong id first"
            else:
                cat = "known: in cands, not top5"
            w = pi if t == NEW else 1 - pi
            n = (d["label"] == NEW).sum() if t == NEW else (d["label"] != NEW).sum()
            rows.append((seed, cat, (1 - (1 / k if k else 0)) * w / n))  # weighted MAP loss
    df = pd.DataFrame(rows, columns=["seed", "cat", "loss"])
    tab = df.groupby(["seed", "cat"]).agg(n=("loss", "size"), loss=("loss", "sum")).groupby("cat").mean()
    tab["share_of_loss"] = tab.loss / tab.loss.sum()
    print(f"\n{sp}: weighted MAP@5 = {1 - tab.loss.sum():.4f}  (pi={pi})")
    print(tab.round(4).sort_values("loss", ascending=False).to_string())
