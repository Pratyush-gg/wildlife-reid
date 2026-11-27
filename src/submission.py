"""Validation and test predictions for the final model (sub09) and for sub08.

sub08: sub07, plus for leopards the whole-gallery LNBNN rescue (WCCN top 30 + up to 10 LNBNN animals outside it as
candidates, and the LNBNN score as a feature). Hyenas are built exactly as in sub07.
sub09: LNBNN searching only the gallery, extra candidates by their best photo, within-query relative features and
LightGBM in the model average (src/lnbnn.py, src/blend.py).

python src/submission.py --lnbnn B_lnbnn2 --how max --blend --out submissions/sub09_lnbnn2_blend.csv   sub09
python src/submission.py --out submissions/sub08_lnbnn.csv                                           sub08
--cached reuses validation features saved by earlier runs (results/D_stack, D_g6b, D_sub09)
"""
import argparse
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
from common import NEW, NEW_SHARE_V3, SEEDS, V3, load, make_split, map5, write_submission
from final_stack import COUNT, SOURCES, round1, src_spread
from final_stack_submission import PROBE, query_cos

SUB07 = {"hyena": [0.9027, 0.9046, 0.8868, 0.8964, 0.8982], "leopard": [0.8746, 0.8856, 0.8883, 0.8669, 0.8649]}
SUB08 = {"hyena": SUB07["hyena"], "leopard": [0.8759, 0.8863, 0.8920, 0.8681, 0.8676]}
RESCUE = ("leopard",)


def build(split, g, q, sp, prefix="B_lnbnn", how="sum"):
    """prefix: B_lnbnn (sub08) or B_lnbnn2 (gallery-only search, lnbnn.gallery_job).
    how: LNBNN votes per animal for the extra candidates, 'sum' over its photos (sub08) or its best photo 'max'."""
    from encounter_sources import src_kenc
    from lnbnn import make_cand, make_src
    fusion.setup(["K=30"])
    sources = [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread]
    fusion.CAND = make_cand(how, src=make_src(prefix)) if sp in RESCUE else None
    try:
        return fusion.build(split, g, q, sources + ([make_src(prefix)] if sp in RESCUE else []))
    finally:
        fusion.CAND = None


def _val(job):
    seed, sp, prefix, how = job
    gal, qry = make_split(seed, **V3)
    return (seed, sp), build(f"seed{seed}", gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True), sp,
                             prefix, how)


def val_features(workers=4, cached=False, prefix="B_lnbnn", species=None, how="sum"):
    """Validation features for every (seed, species), built in parallel (about 0.6 GB per worker)."""
    R, V = fusion.R, {}
    if cached:  # hyena from results/D_stack; leopard from D_g6b (sub08 settings) or D_sub09 (sub09 settings)
        V = {(s, sp): pd.read_pickle(R / "D_stack" / f"{s}_{sp}.pkl") for s in SEEDS for sp in COUNT if sp not in RESCUE}
        leo = {("B_lnbnn", "sum"): R / "D_g6b" / "1_{s}_{sp}.pkl", ("B_lnbnn2", "max"): R / "D_sub09" / "{s}_{sp}.pkl"}
        if (prefix, how) in leo:
            V.update({(s, sp): pd.read_pickle(str(leo[prefix, how]).format(s=s, sp=sp)) for s in SEEDS for sp in RESCUE})
    jobs = [(s, sp, prefix, how) for s in SEEDS for sp in (species or COUNT) if (s, sp) not in V]
    if jobs:
        with ProcessPoolExecutor(workers) as ex:
            V.update(ex.map(_val, jobs))
    return V


def prep(d, blend):
    """sub09 blend: add within-query relative features (z-score and leave-one-out margin of each source's score)."""
    if not blend:
        return d
    from blend import relative
    return relative(d)


def kinds(blend):
    """Models averaged: LR + gradient boosting (sub07, sub08), plus LightGBM for the sub09 blend."""
    if blend:
        import blend  # noqa: F401  registers the "lgbm" model kind in fusion.model
        return ("lr", "hgb", "lgbm")
    return ("lr", "hgb")


def val_predictions(V, blend=False):
    """Out-of-fold ranked guesses for every validation (seed, species), with sub07's fitting (round 2, model average)."""
    out = {}
    for seed, sp in V:
        gal, qry = make_split(seed, **V3)
        d = prep(V[seed, sp], blend)
        d = round1(d, query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)),
                   *fusion.crossfit(d, "lr", True))
        fits = [fusion.crossfit(d, k, True) for k in kinds(blend)]
        p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
        out[seed, sp] = fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp])
    return out


def validate(V, ref=SUB07, name="sub07", blend=False, also=None, preds=None):
    """Per seed against a reference (sub07 or sub08); also=(ref, name) prints a second comparison from the same scores.
    preds: the output of val_predictions, if already computed."""
    preds = preds or val_predictions(V, blend)
    out, raw = {}, {}
    for sp in sorted({k[1] for k in V}, key=list(COUNT).index):
        raw[sp] = np.array([map5(preds[seed, sp], V[seed, sp]["label"], NEW_SHARE_V3[sp]) for seed in SEEDS])
    for r, n in [(ref, name)] + ([also] if also else []):
        out = {sp: raw[sp] - np.array(r[sp]) for sp in raw}
        for sp in out:
            print(f"{sp}: {raw[sp].mean():.4f}, vs {n} {out[sp].mean():+.4f}, better on {(out[sp] > 0).sum()}/5 "
                  f"{np.round(out[sp], 4).tolist()}", flush=True)
        if len(out) == len(COUNT):
            w = sum(COUNT[sp] * out[sp] for sp in COUNT) / sum(COUNT.values())
            print(f"weighted vs {n} {w.mean():+.4f}, better on {(w > 0).sum()}/5", flush=True)
    return out


def main(out, V, prefix="B_lnbnn", how="sum", blend=False):
    tr, te = load()[:2]
    fits = {}
    for sp in COUNT:
        ds1, ds2 = [], []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            d = prep(V[seed, sp], blend)
            ds1.append(d)
            Cw = query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True))
            ds2.append(round1(d, Cw, *fusion.crossfit(d, "lr", True)))
        g, q = tr[tr.species == sp], te[te.species == sp].reset_index(drop=True)
        dt = prep(build("test", g, q, sp, prefix, how), blend)
        (p1, pn1), = fusion.fit_predict(ds1, [dt], "lr", True)
        dt2 = round1(dt, query_cos(g, q), p1, pn1)
        outs = [fusion.fit_predict(ds2, [dt2], k, True)[0] for k in kinds(blend)]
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
    """Share of rows (and first guesses) that differ from a reference submission, per species."""
    te = load()[1]
    a, b = pd.read_csv(ref).set_index("id").predictions, pd.read_csv(path).set_index("id").predictions
    name = Path(ref).stem.split("_")[0]
    for sp, ids in te.groupby("species").id:
        same = (a[ids] == b[ids]).mean()
        first = (a[ids].str.split().str[0] == b[ids].str.split().str[0]).mean()
        print(f"{sp}: rows identical to {name} {same:.2%}, first guess identical {first:.2%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submissions/sub08_lnbnn.csv")
    ap.add_argument("--cached", action="store_true")
    ap.add_argument("--lnbnn", default="B_lnbnn", help="B_lnbnn (sub08) or B_lnbnn2 (gallery-only search)")
    ap.add_argument("--how", default="sum", help="extra candidates by summed votes (sub08) or best photo (max)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--blend", action="store_true", help="sub09: relative features, LR + GBM + LightGBM average")
    a = ap.parse_args()
    if a.lnbnn == "B_lnbnn" and not (fusion.R / "B_lnbnn_leopard_test.npz").exists():
        from lnbnn import lnbnn_job
        lnbnn_job("leopard")  # about 15 minutes, needs faiss-cpu
    if a.lnbnn == "B_lnbnn2":
        from lnbnn import SPLITS, gallery_job
        for s in SPLITS:
            if not (fusion.R / f"B_lnbnn2_leopard_{s}.npz").exists():
                gallery_job("leopard", s)  # about 5 minutes each
    fusion.setup(["K=30"])
    V = val_features(a.workers, a.cached, a.lnbnn, how=a.how)
    validate(V, blend=a.blend, also=(SUB08, "sub08") if (a.lnbnn, a.how) != ("B_lnbnn", "sum") else None)
    main(a.out, V, a.lnbnn, a.how, a.blend)
    compare(a.out)
    if (a.lnbnn, a.how) != ("B_lnbnn", "sum"):
        compare(a.out, "submissions/sub08_lnbnn.csv")
