"""Gemini round 6, part 2: whole-gallery LNBNN adds candidate animals that the WCCN top 30 misses.

Modes (all with the LNBNN score as a feature): WCCN top 40 (more candidates, no rescue), and WCCN top 30 plus up
to 10 LNBNN animals outside it (LNBNN summed over an animal's photos, or its best photo), padded with WCCN 31+.
Needs the LNBNN files and results/D_g6 from experiments/gemini6.py.

python experiments/gemini6b.py [--workers 7] [--threads 2] [--builds 5]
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
import gemini6 as g6
from common import NEW, NEW_SHARE_V3, SEEDS, V3, make_split, map5
from encounter_sources import drop

G = fusion.R / "D_g6b"
SCORES = fusion.R / "gemini6b_scores.pkl"
MODES = {"WCCN top 40": None, "WCCN 30 + LNBNN animal sum": "sum", "WCCN 30 + LNBNN best photo": "max"}


def make_cand(how, base=30, extra=10):
    def cand(prim, split, g, q, names):
        order = np.argsort(-prim, 1, kind="stable")
        if how is None:
            return order[:, :base + extra]
        S = g6.src_lnbnn(split, g, q)
        codes = pd.Index(names).get_indexer(g.identity)
        A = np.zeros((len(q), len(names)), np.float32)
        (np.add if how == "sum" else np.maximum).at(A, (np.arange(len(q))[:, None], codes[None]), S)
        out = np.empty((len(q), base + extra), int)
        for r in range(len(q)):
            top = set(order[r, :base])
            ex = [c for c in np.argsort(-A[r])[:base + extra] if A[r, c] > 0 and c not in top][:extra]
            fill = [c for c in order[r, base:] if c not in set(ex)][:extra - len(ex)]
            out[r] = np.r_[order[r, :base], ex, fill]
        return out
    return cand


def build_job(mode, seed, sp):
    from final_stack_submission import query_cos
    fusion.CAND = make_cand(MODES[mode])
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, ft.sources() + [g6.src_lnbnn])
    d["Cw"] = query_cos(g, q)
    known = np.asarray(d["label"]) != NEW
    hit = d["P"].groupby("qi").y.max().reindex(range(len(q)), fill_value=0).to_numpy() > 0
    path = G / f"{list(MODES).index(mode)}_{seed}_{sp}.pkl"
    pd.to_pickle(d, path)
    return ("build", seed, sp, (mode, float(hit[known].mean())))


def cell_job(mode, seed, sp):
    if mode == "sub07":
        d = drop(pd.read_pickle(g6.G6 / f"{seed}_{sp}.pkl"), [7, 8, 9, 10, 11])
    else:
        d = pd.read_pickle(G / f"{list(MODES).index(mode)}_{seed}_{sp}.pkl")
    Cw = d["Cw"]
    d = ft.beliefs(d, Cw, *fusion.crossfit(d, "lr", True), "r1")
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    s = map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
    return ("cell", seed, sp, (mode, s))


def main():
    a = ft.args()
    G.mkdir(exist_ok=True)
    t0 = time.time()
    scores, recall = {}, {}
    todo = [("cell", "sub07", s, sp) for s in SEEDS for sp in ft.COUNT]
    todo += [("build", m, s, sp) for m in MODES for s in SEEDS for sp in ft.COUNT]

    def on_done(job, out, free):
        kind, seed, sp, res = out
        el = f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free"
        if kind == "build":
            mode, r = res
            recall[mode, seed, sp] = r
            print(f"built {mode} seed {seed} {sp}: true animal among candidates for {r:.3f} of known ({el})", flush=True)
            return [("cell", mode, seed, sp)]
        mode, s = res
        scores.setdefault(((mode, "lr+hgb"), sp), {})[seed] = s
        pd.to_pickle(scores, SCORES)
        print(f"done {mode} seed {seed} {sp}: {s:.4f} ({el})", flush=True)
        return []

    ft.schedule(todo, {"build": build_job, "cell": cell_job}, on_done, a)
    print("\nKnown queries whose true animal is among the candidates (mean over seeds)")
    for m in MODES:
        print(f"  {m:30s} " + ", ".join(f"{sp} {np.mean([recall[m, s, sp] for s in SEEDS]):.4f}" for sp in ft.COUNT))
    ft.summary(scores, ("sub07", "lr+hgb"))
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
