"""Test predictions for the full stack (sub07): sub06 sources + encounter k-reciprocal + SIFT spread, round 2,
and the average of logistic regression and gradient boosting. Trained on the 5 validation splits pooled.

python experiments/final_stack_submission.py [--out submissions/sub07_stack.csv]
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
from common import NEW, SEEDS, V3, feats, load, make_split, write_submission
from encounter_sources import src_kenc
from final_stack import COUNT, SOURCES, round1, src_spread
from global_lib import t_sqrt, t_wccn

PROBE = 0.31113


def query_cos(g, q):
    Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)[1]
    return Zq @ Zq.T


def main(out, V=None):
    """V: validation features from fusion.splits with the same sources, if already built."""
    fusion.setup(["K=30"])
    sources = [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread]
    V = V or fusion.splits(sources)
    tr, te = load()[:2]
    fits = {}
    for sp in COUNT:
        ds1, ds2 = [], []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            d = V[seed, sp]
            Cw = query_cos(gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True))
            ds1.append(d)
            ds2.append(round1(d, Cw, *fusion.crossfit(d, "lr", True)))
        g, q = tr[tr.species == sp], te[te.species == sp].reset_index(drop=True)
        dt = fusion.build("test", g, q, sources)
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submissions/sub07_stack.csv")
    main(ap.parse_args().out)
