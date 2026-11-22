"""Score results/B_tune_<kind>.pkl: pair ROC-AUC and closed-set MAP@5 per SIFT feature."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import NEW, feats, load, make_split, map5
from sift_match import norm


def attach(df, seed=0):
    tr = load()[0]
    gal, qry = make_split(seed)
    lab = dict(zip(qry.id, qry.label))
    idn = dict(zip(tr.id, tr.identity))
    sp = dict(zip(tr.id, tr.species))
    df = df.copy()
    df["label"] = df.qid.map(lab)
    df["gident"] = df.gid.map(idn)
    df["species"] = df.qid.map(sp)
    df["same"] = (df.label == df.gident).astype(int)
    a = norm(feats(pd.DataFrame({"id": df.qid})))
    b = norm(feats(pd.DataFrame({"id": df.gid})))
    df["cos"] = (a * b).sum(1)
    return df


def closed_map(df, score):
    """Known queries; rank identities by max score over shortlist images."""
    k = df[df.label != NEW].assign(s=score[df.label != NEW])
    agg = k.groupby(["qid", "gident"]).s.max().reset_index()
    agg = agg.sort_values(["qid", "s"], ascending=[True, False])
    top = agg.groupby("qid").gident.apply(lambda x: list(x[:5]))
    truth = k.groupby("qid").label.first()
    return map5(top.values, truth[top.index].values)


if __name__ == "__main__":
    kind = sys.argv[1]
    df = attach(pd.read_pickle(f"results/B_tune_{kind}.pkl"))
    fcols = [c for c in df.columns if c[:1] in "mpahl" and c not in ("label",)]
    fcols = [c for c in fcols if df[c].dtype != object]
    for sp, d in df.groupby("species"):
        print(f"\n=== {sp} ({kind}): {d.qid.nunique()} queries, {len(d)} pairs, pos rate {d.same.mean():.3f}")
        print("cos: AUC %.3f  closed MAP %.4f" % (roc_auc_score(d.same, d.cos), closed_map(d, d.cos.values)))
        lo = d.cos < 0.8
        rows = []
        for c in fcols:
            x = d[c].values.astype(float)
            r = dict(feat=c, auc=roc_auc_score(d.same, x), auc_lo=roc_auc_score(d.same[lo], x[lo]),
                     map_sift=closed_map(d, x + 1e-6 * d.cos.values))
            best = max((closed_map(d, d.cos.values + w * np.log1p(x)), w) for w in (0.02, 0.05, 0.1, 0.2))
            r["map_blend"], r["w"] = best
            rows.append(r)
        print(pd.DataFrame(rows).round(4).to_string(index=False))
