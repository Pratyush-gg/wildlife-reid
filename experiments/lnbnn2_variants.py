"""Variants of the leopard LNBNN rescue with the gallery-only LNBNN (B_lnbnn2), each validated against sub08.

python experiments/lnbnn2_variants.py [--workers 5] [--threads 2] [--builds 4]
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
import fusion_tune as ft
from common import NEW_SHARE_V3, SEEDS, V3, make_split, map5
from final_stack import SOURCES, round1, src_spread
from final_stack_submission import query_cos
from submission import SUB08

CACHE = fusion.R / "D_lnbnn2v"
VARIANTS = {  # name: (how, extra)
    "A: 15 animals, summed votes": ("sum", 15),
    "B: 20 animals, summed votes": ("sum", 20),
    "C: 10 animals, best photo": ("max", 10),
    "D: 15 animals, best photo": ("max", 15),
}


def build_job(name, seed):
    from encounter_sources import src_kenc
    from lnbnn import make_cand, src_lnbnn2
    how, extra = VARIANTS[name]
    fusion.setup(["K=30"])
    fusion.CAND = make_cand(how, extra=extra, src=src_lnbnn2)
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == "leopard"], qry[qry.species == "leopard"].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread, src_lnbnn2])
    d = round1(d, query_cos(g, q), *fusion.crossfit(d, "lr", True))
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    s = map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3["leopard"]), d["label"], NEW_SHARE_V3["leopard"])
    recall = float(d["P"].groupby("qi").y.max()[np.asarray(d["label"]) != "new_individual"].mean())
    return ("cell", seed, name, (s, recall))


def main():
    a = ft.args()
    t0, res = time.time(), {}

    def on_done(job, out, free):
        _, seed, name, (s, r) = out
        res[name, seed] = s, r
        print(f"{name} seed {seed}: {s:.4f} (sub08 {SUB08['leopard'][seed]:.4f}), candidate recall {r:.3f} "
              f"({(time.time() - t0) / 60:.0f} min, {free:.1f} GB free)", flush=True)
        return []

    ft.schedule([("cell", n, s) for n in VARIANTS for s in SEEDS], {"cell": build_job}, on_done, a, heavy=("cell",))
    print(f"\n{'variant':30s} {'leopard':>8s} {'vs sub08':>9s} better  overall  recall   per seed")
    for n in VARIANTS:
        d = np.array([res[n, s][0] for s in SEEDS]) - SUB08["leopard"]
        r = np.mean([res[n, s][1] for s in SEEDS])
        print(f"{n:30s} {np.mean([res[n, s][0] for s in SEEDS]):8.4f} {d.mean():+9.4f} {(d > 0).sum()}/5  "
              f"{d.mean() * 1574 / 2791:+.4f}  {r:.3f}   {np.round(d, 4).tolist()}")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
