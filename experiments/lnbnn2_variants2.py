"""Second batch of LNBNN rescue variants, each validated against sub08 (same species):
more LNBNN candidate slots, 10 or 40 voting neighbours, and the rescue for hyenas.

python experiments/lnbnn2_variants2.py [--workers 2] [--threads 2] [--builds 2]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
import fusion_tune as ft
from common import NEW_SHARE_V3, SEEDS, V3, make_split, map5
from final_stack import SOURCES, round1, src_spread
from final_stack_submission import query_cos
from lnbnn import gallery_job
from submission import SUB08

VARIANTS = {  # name: (species, how, base, extra, LNBNN files, voting neighbours)
    "E: WCCN 25 + 15 LNBNN": ("leopard", "sum", 25, 15, "B_lnbnn2", 20),
    "F: 10 voting neighbours": ("leopard", "sum", 30, 10, "B_lnbnn2k10", 10),
    "G: 40 voting neighbours": ("leopard", "sum", 30, 10, "B_lnbnn2k40", 40),
    "H: rescue for hyenas": ("hyena", "sum", 30, 10, "B_lnbnn2", 20),
}


def cell_job(name, seed):
    from encounter_sources import src_kenc
    from lnbnn import make_cand, make_src
    sp, how, base, extra, prefix, _ = VARIANTS[name]
    fusion.setup(["K=30"])
    fusion.CAND = make_cand(how, base=base, extra=extra, src=make_src(prefix))
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread, make_src(prefix)])
    d = round1(d, query_cos(g, q), *fusion.crossfit(d, "lr", True))
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    s = map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
    recall = float(d["P"].groupby("qi").y.max()[np.asarray(d["label"]) != "new_individual"].mean())
    return ("cell", seed, name, (s, recall))


def main():
    a = ft.args()
    t0, res = time.time(), {}
    files = {(sp, prefix, kv) for sp, _, _, _, prefix, kv in VARIANTS.values()}
    need = [(sp, f"seed{s}", kv, prefix) for sp, prefix, kv in files for s in SEEDS
            if not (fusion.R / f"{prefix}_{sp}_seed{s}.npz").exists()]
    have = lambda n, s: (fusion.R / f"{VARIANTS[n][4]}_{VARIANTS[n][0]}_seed{s}.npz").exists()
    sent = set()

    def ready():
        jobs = [("cell", n, s) for n in VARIANTS for s in SEEDS if have(n, s) and (n, s) not in sent]
        sent.update((j[1], j[2]) for j in jobs)
        return jobs

    def on_done(job, out, free):
        el = f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free"
        if out[0] == "lnbnn2":
            print(f"LNBNN files {job[1:]} done ({el})", flush=True)
            return ready()
        _, seed, name, (s, r) = out
        res[name, seed] = s, r
        print(f"{name} seed {seed}: {s:.4f} (sub08 {SUB08[VARIANTS[name][0]][seed]:.4f}), recall {r:.3f} ({el})", flush=True)
        return []

    ft.schedule([("lnbnn2", *x) for x in need] + ready(), {"lnbnn2": _lnb, "cell": cell_job}, on_done, a,
                heavy=("lnbnn2", "cell"))
    print(f"\n{'variant':28s} {'score':>7s} {'vs sub08':>9s} better  overall  recall   per seed")
    for n, (sp, *_) in VARIANTS.items():
        d = np.array([res[n, s][0] for s in SEEDS]) - SUB08[sp]
        share = {"leopard": 1574, "hyena": 1217}[sp] / 2791
        print(f"{n:28s} {np.mean([res[n, s][0] for s in SEEDS]):7.4f} {d.mean():+9.4f} {(d > 0).sum()}/5  "
              f"{d.mean() * share:+.4f}  {np.mean([res[n, s][1] for s in SEEDS]):.3f}   {np.round(d, 4).tolist()}")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


def _lnb(sp, split, kv, prefix):
    return gallery_job(sp, split, kv=kv, prefix=prefix)


if __name__ == "__main__":
    main()
