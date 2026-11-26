"""XGBoost in the sub07 stack (Gemini's settings), alone, residual from the LR log-odds, and blended.

Needs the sub07 features saved by experiments/fusion_tune.py (results/D_stack).
python experiments/xgb_check.py [--workers 3] [--threads 2]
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
from common import NEW_SHARE_V3, SEEDS, map5

SCORES = fusion.R / "xgb_scores.pkl"


class XGB:
    def __init__(self, res=False):
        self.res = res

    def fit(self, X, y):
        from xgboost import XGBClassifier
        X, y = np.asarray(X, np.float32), np.asarray(y)
        self.lr = fusion.model("lr").fit(X, y) if self.res else None
        self.m = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, min_child_weight=20, subsample=0.7,
                               colsample_bytree=0.6, reg_lambda=15, tree_method="hist", n_jobs=ft.T, random_state=0)
        self.m.fit(X, y, base_margin=self._z(X) if self.res else None)
        return self

    def _z(self, X):
        return ft.logit(self.lr.predict_proba(X)[:, 1])

    def predict_proba(self, X):
        X = np.asarray(X, np.float32)
        raw = self.m.predict(X, output_margin=True, base_margin=self._z(X) if self.res else None)
        p = ft.sig(raw)
        return np.c_[1 - p, p]


_model = fusion.model
fusion.model = lambda kind: XGB(kind == "xgb_res") if kind in ("xgb", "xgb_res") else _model(kind)


def cell_job(seed, sp):
    d = pd.read_pickle(ft.CACHE / f"{seed}_{sp}.pkl")
    d = ft.beliefs(d, d["Cw"], *fusion.crossfit(d, "lr", True), "r1")
    f = {k: fusion.crossfit(d, k, True) for k in ("lr", "hgb", "xgb", "xgb_res")}
    avg = lambda *ks: (np.mean([f[k][0] for k in ks], 0), np.mean([f[k][1] for k in ks], 0))
    blends = {"lr+hgb": avg("lr", "hgb"), "xgb": avg("xgb"), "lr+xgb": avg("lr", "xgb"), "xgb_res": avg("xgb_res"),
              "lr+xgb_res": avg("lr", "xgb_res"), "lr+hgb+xgb": avg("lr", "hgb", "xgb")}
    s = {c: map5(fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
         for c, (p, pn) in blends.items()}
    return ("cell", seed, sp, s)


def main():
    a = ft.args()
    t0, scores = time.time(), {}

    def on_done(job, out, free):
        _, seed, sp, s = out
        for c, v in s.items():
            scores.setdefault((("sub07 features", c), sp), {})[seed] = v
        pd.to_pickle(scores, SCORES)
        print(f"done seed {seed} {sp}: sub07 {s['lr+hgb']:.4f}, lr+xgb {s['lr+xgb']:.4f} "
              f"({(time.time() - t0) / 60:.0f} min, {free:.1f} GB free)", flush=True)
        return []

    ft.schedule([("cell", s, sp) for s in SEEDS for sp in ft.COUNT], {"cell": cell_job}, on_done, a)
    ft.summary(scores)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
