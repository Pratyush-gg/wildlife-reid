"""Re-test features that failed with logistic regression alone, now inside the sub07 stack (round 2 + LR/GBM average).

python experiments/stack_revive.py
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
from common import NEW_SHARE_V3, SEEDS, V3, make_split, map5
from encounter_sources import drop, src_ebwccn, src_kenc, src_taulr
from final_stack import COUNT, SOURCES, fit, src_spread
from final_stack_submission import query_cos
from flank_sources import src_flankclf, src_sameflank
from next_ideas import add_agree, src_xflank

EXTRA = {7: "flank classifier", 8: "same-flank WCCN", 9: "encounter-balanced WCCN", 10: "tau classifier", 11: "cross-flank WCCN"}
ALL_EXTRA = list(EXTRA)

CELLS = {name: ([s for s in ALL_EXTRA if s != k], None) for k, name in EXTRA.items()}
CELLS = {"sub07": (ALL_EXTRA, None), **CELLS,
         "agreement": (ALL_EXTRA, "agree"), "quality": (ALL_EXTRA, "quality"), "all extras": ([], None)}


def prepare(d, dropped, extra):
    d = drop(d, dropped, quality=extra == "quality")
    return add_agree(d) if extra == "agree" else d


if __name__ == "__main__":
    t0 = time.time()
    fusion.setup(["K=30"])
    V = fusion.splits([fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread, src_flankclf, src_sameflank,
                                                                  src_ebwccn, src_taulr, src_xflank])
    print(f"features built in {(time.time() - t0) / 60:.0f} min", flush=True)
    Cws = {}
    for seed in SEEDS:
        gal, qry = make_split(seed, **V3)
        for sp in COUNT:
            Cws[seed, sp] = query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True))
    score = {}
    for name, (dropped, extra) in CELLS.items():
        for sp in COUNT:
            s = []
            for seed in SEEDS:
                d, p, pn = fit(prepare(V[seed, sp], dropped, extra), True, True, Cws[seed, sp])
                s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
            score[name, sp] = np.array(s)
            diff = score[name, sp] - score["sub07", sp]
            print(f"{name:24s} {sp:8s} {np.mean(s):.4f} vs sub07 {diff.mean():+.4f}, better on {(diff > 0).sum()}/5 "
                  f"{np.round(diff, 4).tolist()}", flush=True)
        w = sum(COUNT[sp] * (score[name, sp] - score["sub07", sp]) for sp in COUNT) / sum(COUNT.values())
        print(f"{name:24s} weighted {w.mean():+.4f}, better on {(w > 0).sum()}/5", flush=True)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")
