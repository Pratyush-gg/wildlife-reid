"""Test predictions for sub08: sub07, plus for leopards the whole-gallery LNBNN rescue (WCCN top 30 + up to 10
LNBNN animals outside it as candidates, and the LNBNN score as a feature). Hyenas are built exactly as in sub07.

python experiments/sub08_submission.py [--out submissions/sub08_lnbnn.csv] [--cached]
--cached reuses the validation features saved by experiments/fusion_tune.py and gemini6b.py
"""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
from common import NEW, NEW_SHARE_V3, SEEDS, V3, load, make_split, map5, write_submission
from final_stack import COUNT, SOURCES, round1, src_spread
from final_stack_submission import PROBE, query_cos

SUB07 = {"hyena": [0.9027, 0.9046, 0.8868, 0.8964, 0.8982], "leopard": [0.8746, 0.8856, 0.8883, 0.8669, 0.8649]}
RESCUE = ("leopard",)


def build(split, g, q, sp):
    from encounter_sources import src_kenc
    from gemini6 import src_lnbnn
    from gemini6b import make_cand
    fusion.setup(["K=30"])
    sources = [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread]
    fusion.CAND = make_cand("sum") if sp in RESCUE else None
    try:
        return fusion.build(split, g, q, sources + ([src_lnbnn] if sp in RESCUE else []))
    finally:
        fusion.CAND = None


def _val(job):
    seed, sp = job
    gal, qry = make_split(seed, **V3)
    return job, build(f"seed{seed}", gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True), sp)


def val_features(workers=4, cached=False):
    """Validation features for every (seed, species), built in parallel (about 0.6 GB per worker)."""
    if cached:
        R = fusion.R
        return {(s, sp): pd.read_pickle(R / "D_g6b" / f"1_{s}_{sp}.pkl" if sp in RESCUE else R / "D_stack" / f"{s}_{sp}.pkl")
                for s in SEEDS for sp in COUNT}
    jobs = [(s, sp) for s in SEEDS for sp in COUNT]
    with ProcessPoolExecutor(workers) as ex:
        return dict(ex.map(_val, jobs))


def validate(V):
    """sub08 per seed with sub07's fitting (round 2, LR + GBM average), against sub07."""
    out = {}
    for sp in COUNT:
        s = []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            d = V[seed, sp]
            d = round1(d, query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)),
                       *fusion.crossfit(d, "lr", True))
            fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
            p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
            s.append(map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp]))
        out[sp] = np.array(s) - SUB07[sp]
        print(f"{sp}: {np.mean(s):.4f}, vs sub07 {out[sp].mean():+.4f}, better on {(out[sp] > 0).sum()}/5 "
              f"{np.round(out[sp], 4).tolist()}", flush=True)
    w = sum(COUNT[sp] * out[sp] for sp in COUNT) / sum(COUNT.values())
    print(f"weighted vs sub07 {w.mean():+.4f}, better on {(w > 0).sum()}/5")
    return out


def main(out, V):
    tr, te = load()[:2]
    fits = {}
    for sp in COUNT:
        ds1, ds2 = [], []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            d = V[seed, sp]
            ds1.append(d)
            Cw = query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True))
            ds2.append(round1(d, Cw, *fusion.crossfit(d, "lr", True)))
        g, q = tr[tr.species == sp], te[te.species == sp].reset_index(drop=True)
        dt = build("test", g, q, sp)
        (p1, pn1), = fusion.fit_predict(ds1, [dt], "lr", True)
        dt2 = round1(dt, query_cos(g, q), p1, pn1)
        outs = [fusion.fit_predict(ds2, [dt2], k, True)[0] for k in ("lr", "hgb")]
        p, pn = np.mean([o[0] for o in outs], 0), np.mean([o[1] for o in outs], 0)
        pi0 = np.mean([fusion.share0(x) for x in ds1])
        fits[sp] = dt2, p, pn, pi0, fusion.em_prior(pn, pi0)
    scale = PROBE * len(te) / sum(f[4] * len(f[0]["ids"]) for f in fits.values())
    print(f"probe share {PROBE}: EM estimates scaled by {scale:.3f}")
    preds = {}
    for sp, (d, p, pn, pi0, em) in fits.items():
        r = fusion.rank(d, p, pn, "raw", pi0, em * scale)
        preds.update(zip(d["ids"], r))
        print(f"test {sp}: EM new share {em:.3f} | NEW first {np.mean([x[0] == NEW for x in r]):.1%}")
    write_submission(preds, out)


def compare(path, ref="submissions/sub07_stack.csv"):
    """Share of rows (and first guesses) that differ from sub07, per species."""
    te = load()[1]
    a, b = pd.read_csv(ref).set_index("id").predictions, pd.read_csv(path).set_index("id").predictions
    for sp, ids in te.groupby("species").id:
        same = (a[ids] == b[ids]).mean()
        first = (a[ids].str.split().str[0] == b[ids].str.split().str[0]).mean()
        print(f"{sp}: rows identical to sub07 {same:.2%}, first guess identical {first:.2%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submissions/sub08_lnbnn.csv")
    ap.add_argument("--cached", action="store_true")
    a = ap.parse_args()
    if not (fusion.R / "B_lnbnn_leopard_test.npz").exists():
        from gemini6 import lnbnn_job
        lnbnn_job("leopard")  # about 15 minutes, needs faiss-cpu
    fusion.setup(["K=30"])
    V = val_features(cached=a.cached)
    validate(V)
    main(a.out, V)
    compare(a.out)
