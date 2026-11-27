"""Last try on top of sub09: within-query relative features and/or LightGBM in the average (Step 47's best blend).

Leopard features with sub09's settings are built once into results/D_sub09/; hyena features come from results/D_stack.
python experiments/sub09_blend_check.py [--workers 4] [--threads 2] [--builds 2]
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
from final_stack import round1
from final_stack_submission import query_cos

CACHE = fusion.R / "D_sub09"
VARIANTS = {  # name: (relative features, models averaged)
    "sub09": (False, ("lr", "hgb")),
    "+ relative features": (True, ("lr", "hgb")),
    "+ LightGBM": (False, ("lr", "hgb", "lgbm")),
    "+ both (suggested)": (True, ("lr", "hgb", "lgbm")),
}


def path(seed, sp):
    return CACHE / f"{seed}_{sp}.pkl" if sp == "leopard" else ft.CACHE / f"{seed}_{sp}.pkl"


def build_job(seed):
    from submission import build
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == "leopard"], qry[qry.species == "leopard"].reset_index(drop=True)
    d = build(f"seed{seed}", g, q, "leopard", "B_lnbnn2", "max")
    d["Cw"] = query_cos(g, q)
    pd.to_pickle(d, CACHE / f"{seed}_leopard.tmp")
    (CACHE / f"{seed}_leopard.tmp").replace(path(seed, "leopard"))
    return ("build", seed, "leopard", None)


def cell_job(name, seed, sp):
    rel, kinds = VARIANTS[name]
    d = pd.read_pickle(path(seed, sp))
    if rel:
        d = ft.relative(d)
    d = round1(d, d["Cw"], *fusion.crossfit(d, "lr", True))
    fits = [fusion.crossfit(d, k, True) for k in kinds]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    s = map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
    return ("cell", seed, sp, (name, s))


def main():
    a = ft.args()
    CACHE.mkdir(exist_ok=True)
    t0, score = time.time(), {}
    cells = lambda s, sp: [("cell", n, s, sp) for n in VARIANTS]
    todo = [("build", s) for s in SEEDS if not path(s, "leopard").exists()]
    todo += [c for s in SEEDS for sp in ft.COUNT if path(s, sp).exists() for c in cells(s, sp)]

    def on_done(job, out, free):
        kind, seed, sp, res = out
        el = f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free"
        if kind == "build":
            print(f"built leopard seed {seed} ({el})", flush=True)
            return cells(seed, "leopard")
        name, s = res
        score.setdefault((name, sp), {})[seed] = s
        print(f"{name} seed {seed} {sp}: {s:.4f} ({el})", flush=True)
        return []

    ft.schedule(todo, {"build": build_job, "cell": cell_job}, on_done, a)
    print(f"\n{'variant':22s} {'hyena':>8s} {'leopard':>8s} {'overall':>8s} better  per seed (overall)")
    for n in VARIANTS:
        dsp = {sp: np.array([score[n, sp][s] - score["sub09", sp][s] for s in SEEDS]) for sp in ft.COUNT}
        w = sum(ft.COUNT[sp] * dsp[sp] for sp in ft.COUNT) / sum(ft.COUNT.values())
        flag = "  <-- passes (+0.003, 4/5)" if w.mean() >= 0.003 and (w > 0).sum() >= 4 else ""
        print(f"{n:22s} {dsp['hyena'].mean():+8.4f} {dsp['leopard'].mean():+8.4f} {w.mean():+8.4f} {(w > 0).sum()}/5  "
              f"{np.round(w, 4).tolist()}{flag}")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
