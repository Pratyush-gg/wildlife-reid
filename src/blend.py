"""The two fusion additions of sub09: within-query relative features, and LightGBM as a third model in the average.

Importing this module registers the model kind "lgbm" in fusion.model.
"""
import os

import numpy as np

import fusion

THREADS = int(os.environ.get("TUNE_THREADS", "2"))


def relative(d):
    """Within-query z-score and leave-one-out margin of every source's best score."""
    P = d["P"].copy()
    g = P.groupby("qi")
    for c in [c for c in P.columns if c.startswith("mx")]:
        mean, std, top = g[c].transform("mean"), g[c].transform("std"), g[c].transform("max")
        second = g[c].transform(lambda s: s.nlargest(2).iloc[-1])
        P[f"z_{c}"] = (P[c] - mean) / (std + 1e-9)
        P[f"loo_{c}"] = P[c] - np.where(P[c] >= top, second, top)
    return dict(d, P=P)


class LightGBM:
    """LightGBM with the settings used in sub09 (300 trees, 10 leaves, 60% of features and 80% of rows per tree)."""
    def fit(self, X, y):
        from lightgbm import LGBMClassifier
        self.m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=10, min_child_samples=40,
                                colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=15,
                                n_jobs=THREADS, verbose=-1, random_state=0)
        self.m.fit(np.asarray(X, np.float32), np.asarray(y))
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.m.predict(np.asarray(X, np.float32), raw_score=True)))
        return np.c_[1 - p, p]


_model = fusion.model
fusion.model = lambda kind: LightGBM() if kind == "lgbm" else _model(kind)
