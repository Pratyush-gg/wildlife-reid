"""What sets apart the confident errors of sub07: queries where NEW beats c1 by more than 0.4 but the answer is c1.

Needs the saved out-of-fold predictions from experiments/new_decision.py.
python experiments/tail_check.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import SEEDS, V3, _encounters, make_split
from fusion import side
from new_decision import OOF, table
from sift_match import PK

ids = np.load(PK / "ids.npy")
nkp = pd.Series(np.diff(np.load(PK / "off.npy")), index=ids)
rows = []
for s in SEEDS:
    gal, qry = make_split(s, **V3)
    for sp in ("hyena", "leopard"):
        o = pd.read_pickle(OOF / f"{s}_{sp}.pkl")
        tb = table(o, sp)
        g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
        P = tb["P"]
        c1 = P[P.k == 0].set_index("qi")
        others = P[P.k > 0].groupby("qi").mx0.max()
        names = o["d"]["names"]
        animal = names[c1.j.reindex(range(len(q))).to_numpy()]
        gs = pd.DataFrame({"a": g.identity.to_numpy(), "s": side(g.viewpoint), "e": _encounters(g, 0.85)})
        flanks = gs.groupby("a").s.apply(set)
        qs = side(q.viewpoint)
        diff = tb["snew"] - tb["K"][:, 0]
        rows.append(pd.DataFrame({
            "species": sp, "diff": diff, "w": tb["w"],
            "truth": np.where(tb["is_new"], "NEW", np.where(tb["t"] == 0, "c1", "other known")),
            "query not a flank view": qs == 0,
            "c1 has no photo of the query's flank": [qq == 0 or qq not in flanks[a] for qq, a in zip(qs, animal)],
            "query < 50 keypoints": nkp.reindex(q.id).to_numpy() < 50,
            "WCCN margin c1 - next": c1.mx0.reindex(range(len(q))).to_numpy() - others.reindex(range(len(q))).to_numpy(),
            "c1 photos": gs.groupby("a").size().reindex(animal).to_numpy(),
            "c1 encounters": gs.groupby("a").e.nunique().reindex(animal).to_numpy(),
            "c1 SIFT inliers": c1.mx2.reindex(range(len(q))).to_numpy(),
        }))
df = pd.concat(rows, ignore_index=True)
feat = ["query not a flank view", "c1 has no photo of the query's flank", "query < 50 keypoints"]
num = ["WCCN margin c1 - next", "c1 photos", "c1 encounters", "c1 SIFT inliers"]
for sp in ("hyena", "leopard"):
    d = df[df.species == sp]
    groups = {"tail, truly c1": d[(d["diff"] > 0.4) & (d.truth == "c1")],
              "tail, truly NEW": d[(d["diff"] > 0.4) & (d.truth == "NEW")],
              "confident right (diff < -0.3, c1)": d[(d["diff"] < -0.3) & (d.truth == "c1")]}
    print(f"\n{sp} (5 seeds pooled)")
    t = pd.DataFrame({n: [len(x)] + [f"{x[c].mean():.0%}" for c in feat] + [f"{x[c].median():.2f}" for c in num]
                      for n, x in groups.items()}, index=["queries"] + feat + [f"median {c}" for c in num])
    print(t.to_string())
    tail = d[d["diff"] > 0.4]
    print("  weighted share of c1 inside tail subgroups (needs > 50% to be worth promoting c1):")
    subs = {**{c: tail[c] for c in feat}, "WCCN margin in top quarter": tail["WCCN margin c1 - next"] >= tail["WCCN margin c1 - next"].quantile(0.75),
            "c1 SIFT inliers >= 5": tail["c1 SIFT inliers"] >= 5, "whole tail": pd.Series(True, index=tail.index)}
    for n, m in subs.items():
        x = tail[m]
        print(f"    {n:40s} {len(x):5d} queries, weighted c1 share {x.w[x.truth == 'c1'].sum() / x.w.sum():.1%}")
