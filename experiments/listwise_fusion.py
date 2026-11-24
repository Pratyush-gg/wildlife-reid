"""Compare a joint candidate-versus-NEW softmax with the binary LR fusion.

The model is cross-fitted by query identity and ignores known queries whose
correct identity was not retrieved into the candidate list.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW_SHARE_V3, SEEDS, map5

SOURCES = ["K=30", "npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers",
           "proto", "animal:lr:10:balanced"]
TAG = "D3_" + "_".join(s.replace(":", "-").replace("=", "") for s in SOURCES)
REGULARIZATION = 1.0


def _matrix(d, pair_columns, query_columns, pair_imputer, pair_scaler, query_imputer, query_scaler,
            fit_transformers=False):
    P, Q = d["P"], d["Q"]
    if fit_transformers:
        XP = pair_scaler.fit_transform(pair_imputer.fit_transform(P[pair_columns]))
        XQ = query_scaler.fit_transform(query_imputer.fit_transform(Q[query_columns]))
    else:
        XP = pair_scaler.transform(pair_imputer.transform(P[pair_columns]))
        XQ = query_scaler.transform(query_imputer.transform(Q[query_columns]))
    nq = len(Q)
    k = int(P["rank"].max()) + 1
    pair = np.zeros((nq, k, XP.shape[1]))
    target = np.zeros((nq, k), dtype=bool)
    pair[P.qi.to_numpy(), P["rank"].to_numpy()] = XP
    target[P.qi.to_numpy(), P["rank"].to_numpy()] = P.y.to_numpy().astype(bool)
    return pair, XQ, target, Q.is_new.to_numpy().astype(bool)


def _fit(d, pair_columns, query_columns, regularization=REGULARIZATION):
    pair_imputer = SimpleImputer(keep_empty_features=True)
    query_imputer = SimpleImputer(keep_empty_features=True)
    pair_scaler, query_scaler = StandardScaler(), StandardScaler()
    Xp, Xq, correct, is_new = _matrix(
        d, pair_columns, query_columns, pair_imputer, pair_scaler, query_imputer, query_scaler, True)
    n, k, fp = Xp.shape
    fq = Xq.shape[1]
    valid = is_new | correct.any(1)
    Xp, Xq, correct, is_new = Xp[valid], Xq[valid], correct[valid], is_new[valid]
    targets = np.where(is_new, k, correct.argmax(1))
    if not len(targets):
        raise ValueError("listwise training split has no retrievable known or NEW queries")

    def objective(theta):
        wp = theta[:fp]
        wq = theta[fp:fp + fq]
        wn = theta[fp + fq:fp + 2 * fq]
        bp, bn = theta[-2:]
        known = np.einsum("nkf,f->nk", Xp, wp) + (Xq @ wq + bp)[:, None]
        new = Xq @ wn + bn
        logits = np.column_stack([known, new])
        normalizer = logsumexp(logits, axis=1)
        loss = np.mean(normalizer - logits[np.arange(len(targets)), targets])
        loss += 0.5 * regularization * np.dot(theta[:-2], theta[:-2]) / len(targets)
        residual = softmax(logits, axis=1)
        residual[np.arange(len(targets)), targets] -= 1
        residual /= len(targets)
        grad = np.zeros_like(theta)
        grad[:fp] = np.einsum("nk,nkf->f", residual[:, :k], Xp) + regularization * wp / len(targets)
        grad[fp:fp + fq] = Xq.T @ residual[:, :k].sum(1) + regularization * wq / len(targets)
        grad[fp + fq:fp + 2 * fq] = Xq.T @ residual[:, k] + regularization * wn / len(targets)
        grad[-2] = residual[:, :k].sum()
        grad[-1] = residual[:, k].sum()
        return loss, grad

    initial = np.zeros(fp + 2 * fq + 2)
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      options={"maxiter": 200, "ftol": 1e-8})
    if not result.success:
        raise RuntimeError(f"joint softmax did not converge: {result.message}")
    model = (result.x, pair_columns, query_columns, pair_imputer, pair_scaler, query_imputer, query_scaler)
    return model


def _predict(d, model):
    theta, pc, qc, pi, ps, qi, qs = model
    Xp, Xq, _, _ = _matrix(d, pc, qc, pi, ps, qi, qs)
    n, k, fp = Xp.shape
    fq = Xq.shape[1]
    wp = theta[:fp]
    wq = theta[fp:fp + fq]
    wn = theta[fp + fq:fp + 2 * fq]
    bp, bn = theta[-2:]
    known = np.einsum("nkf,f->nk", Xp, wp) + (Xq @ wq + bp)[:, None]
    new = Xq @ wn + bn
    probability = softmax(np.column_stack([known, new]), axis=1)
    return probability[:, :k].ravel(), probability[:, k]


def crossfit(d, folds=5):
    pair_columns, query_columns = fusion.cols(d["P"], True), fusion.cols(d["Q"], True)
    p = np.empty(len(d["P"]))
    pn = np.empty(len(d["Q"]))
    qi = d["P"].qi.to_numpy()
    for train_ix, test_ix in GroupKFold(folds).split(d["Q"], groups=d["group"]):
        train_mask = np.isin(np.arange(len(pn)), train_ix)
        test_mask = np.isin(np.arange(len(pn)), test_ix)
        train, test = fusion.subset(d, train_mask), fusion.subset(d, test_mask)
        model = _fit(train, pair_columns, query_columns)
        p_fold, pn_fold = _predict(test, model)
        p[test_mask[qi]], pn[test_mask] = p_fold, pn_fold
    return p, pn


def main():
    fusion.setup(SOURCES)
    cache = pd.read_pickle(fusion.R / f"D_val_{TAG}.pkl")
    V, oof = cache["V"], cache["oof"]
    rows = []
    for species in ("hyena", "leopard"):
        pi = NEW_SHARE_V3[species]
        for seed in SEEDS:
            d = V[seed, species]
            p, pn = crossfit(d)
            pred = fusion.rank(d, p, pn, "raw", fusion.share0(d), pi)
            joint = map5(pred, d["label"], pi)
            base_p, base_pn = oof[species, "lr", True][SEEDS.index(seed)]
            base_pred = fusion.rank(d, base_p, base_pn, "raw", fusion.share0(d), pi)
            baseline = map5(base_pred, d["label"], pi)
            rows.append(dict(seed=seed, species=species, baseline=baseline, joint=joint, delta=joint - baseline))
    result = pd.DataFrame(rows)
    print(result.groupby("species").agg(
        baseline=("baseline", "mean"), joint=("joint", "mean"), delta=("delta", "mean"),
        positive_seeds=("delta", lambda x: int((x > 0).sum()))).round(5).to_string())
    print(result.to_string(index=False))
    result.to_csv(fusion.R / "listwise_fusion_v3.csv", index=False)


if __name__ == "__main__":
    main()
