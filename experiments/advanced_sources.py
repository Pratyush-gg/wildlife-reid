"""Compare flank, MLP, and kernel sources on the sub06 V3 validation features.

Run after ``run_all.py`` has written the sub06 fusion cache. MLP results are
experimental only; verify competition rules before submitting that model.
"""
import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import solve
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW_SHARE_V3, SEEDS, feats, map5
from global_lib import _class_means, l2, pca_basis, side, t_sqrt, t_wccn

SOURCES = ["K=30", "npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers",
           "proto", "animal:lr:10:balanced"]
TAG = "D3_" + "_".join(s.replace(":", "-").replace("=", "") for s in SOURCES)


def _same_flank_wccn(g, q, d=1024, lam=0.3):
    Ag, Aq = t_sqrt(feats(g), feats(q))
    mu = Ag.mean(0)
    P, _ = pca_basis(Ag - mu, d)
    Ag, Aq = (Ag - mu) @ P, (Aq - mu) @ P
    labels = pd.MultiIndex.from_arrays([g.identity.to_numpy(), side(g.viewpoint)])
    codes, _ = pd.factorize(labels, sort=True)
    R = Ag - _class_means(Ag, codes)
    Sw = R.T @ R / max(len(R) - len(np.unique(codes)), 1)
    Sw += lam * np.trace(Sw) / d * np.eye(d)
    ev, V = np.linalg.eigh(Sw)
    W = V / np.sqrt(np.maximum(ev, 1e-12))
    return l2(Ag @ W), l2(Aq @ W), codes


def _identity_scores(prob, classifier_classes, class_to_identity, n_identity, agg):
    out = np.full((len(prob), n_identity), -np.inf)
    for column, group in enumerate(classifier_classes):
        identity = class_to_identity[int(group)]
        if agg == "max":
            out[:, identity] = np.maximum(out[:, identity], np.log(np.maximum(prob[:, column], 1e-12)))
        else:
            out[:, identity] = np.logaddexp(out[:, identity], np.log(np.maximum(prob[:, column], 1e-12)))
    return out


def flank_source(agg):
    def source(split, g, q):
        Zg, Zq, group_codes = _same_flank_wccn(g, q)
        identities, image_codes = np.unique(g.identity.to_numpy(), return_inverse=True)
        group_to_identity = np.empty(group_codes.max() + 1, dtype=int)
        for image, group in enumerate(group_codes):
            group_to_identity[group] = image_codes[image]
        clf = LogisticRegression(max_iter=3000, class_weight="balanced")
        clf.fit(Zg, group_codes)
        scores = _identity_scores(clf.predict_proba(Zq), clf.classes_, group_to_identity,
                                  len(identities), agg)
        return scores[:, image_codes]
    source.__name__ = f"flank_subclass_{agg}"
    return source


def _hidden(model, X):
    for coef, intercept in zip(model.coefs_[:-1], model.intercepts_[:-1]):
        X = X @ coef + intercept
        X = np.maximum(X, 0) if model.activation == "relu" else np.tanh(X)
    return l2(X)


def mlp_sources():
    cache = {}

    def predict(split, g, q):
        key = (split, tuple(g.id))
        if key not in cache:
            Zg, Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)
            identities, codes = np.unique(g.identity.to_numpy(), return_inverse=True)
            counts = np.bincount(codes)
            sample_weight = 1 / np.sqrt(counts[codes])
            sample_weight /= sample_weight.mean()
            probabilities, train_hidden, query_hidden = [], [], []
            for seed in range(3):
                clf = MLPClassifier(hidden_layer_sizes=(512, 256), alpha=0.1, max_iter=120,
                                    early_stopping=False, batch_size=256, random_state=seed)
                clf.fit(Zg, codes, sample_weight=sample_weight)
                probabilities.append(clf.predict_proba(Zq))
                train_hidden.append(_hidden(clf, Zg))
                query_hidden.append(_hidden(clf, Zq))
            prob = np.mean(probabilities, axis=0)
            prob_by_id = _identity_scores(prob, clf.classes_, np.arange(len(identities)),
                                          len(identities), "sum")
            H = np.mean(train_hidden, axis=0)
            Hq = np.mean(query_hidden, axis=0)
            prototypes = np.zeros((len(identities), H.shape[1]))
            np.add.at(prototypes, codes, H)
            prototypes /= counts[:, None]
            hidden_scores = l2(Hq) @ l2(prototypes).T
            cache[key] = (prob_by_id[:, codes], hidden_scores[:, codes])
        return cache[key]

    def probabilities(split, g, q):
        return predict(split, g, q)[0]

    def hidden(split, g, q):
        return predict(split, g, q)[1]

    probabilities.__name__ = "mlp_prob_ensemble"
    hidden.__name__ = "mlp_hidden_ensemble"
    return probabilities, hidden


def krr_source(alpha=0.1, gamma=1.0):
    def source(split, g, q):
        Zg, Zq = t_wccn(feats(g), feats(q), g, d=1024, lam=0.3, base=t_sqrt)
        identities, codes = np.unique(g.identity.to_numpy(), return_inverse=True)
        counts = np.bincount(codes)
        root_weight = 1 / np.sqrt(counts[codes])
        root_weight /= np.sqrt(np.mean(root_weight**2))
        G = np.clip(Zg @ Zg.T, -1, 1)
        K = np.exp(-gamma * np.maximum(2 - 2 * G, 0))
        A = (root_weight[:, None] * K) * root_weight[None, :]
        A.flat[::len(A) + 1] += alpha
        Y = np.zeros((len(g), len(identities)))
        Y[np.arange(len(g)), codes] = 1
        coefficients = solve(A, root_weight[:, None] * Y, assume_a="pos", check_finite=False)
        Kq = np.exp(-gamma * np.maximum(2 - 2 * np.clip(Zq @ Zg.T, -1, 1), 0))
        scores = Kq @ (root_weight[:, None] * coefficients)
        return scores[:, codes]
    source.__name__ = f"rbf_krr_a{alpha:g}_g{gamma:g}"
    return source


def asnorm_source(k=50):
    base = fusion.src_npz("A_best")

    def source(split, g, q):
        S = base(split, g, q).astype(np.float32, copy=False)
        n = min(k, *S.shape)
        q_cohort = np.partition(S, -n, axis=1)[:, -n:]
        g_cohort = np.partition(S, -n, axis=0)[-n:, :]
        q_mean, q_std = q_cohort.mean(1, keepdims=True), q_cohort.std(1, keepdims=True)
        g_mean, g_std = g_cohort.mean(0, keepdims=True), g_cohort.std(0, keepdims=True)
        return 0.5 * ((S - q_mean) / np.maximum(q_std, 1e-4) +
                      (S - g_mean) / np.maximum(g_std, 1e-4))

    source.__name__ = f"asnorm_A_best_k{k}"
    return source


def _selected_columns(frame, tt, base_sources, kept_sources):
    columns = fusion.cols(frame, tt)
    out = []
    for column in columns:
        match = re.fullmatch(r"(?:mx|t2|mn|gap|nfire)(\d+)", column)
        if match and int(match.group(1)) >= base_sources and int(match.group(1)) not in kept_sources:
            continue
        match = re.fullmatch(r"top1_(\d+)|qfire(\d+)", column)
        if match:
            source_ix = int(match.group(1) or match.group(2))
            if source_ix >= base_sources and source_ix not in kept_sources:
                continue
        out.append(column)
    return out


def crossfit_selected(d, kept_sources, base_sources, folds=5):
    p, pn = np.empty(len(d["P"])), np.empty(len(d["Q"]))
    qi = d["P"].qi.to_numpy()
    pc = _selected_columns(d["P"], True, base_sources, kept_sources)
    qc = _selected_columns(d["Q"], True, base_sources, kept_sources)
    for train_ix, test_ix in GroupKFold(folds).split(d["Q"], groups=d["group"]):
        train_mask = np.isin(np.arange(len(pn)), train_ix)
        test_mask = np.isin(np.arange(len(pn)), test_ix)
        train, test = fusion.subset(d, train_mask), fusion.subset(d, test_mask)
        pair_model = fusion.model("lr").fit(train["P"][pc], train["P"].y)
        new_model = fusion.model("lr").fit(train["Q"][qc], train["Q"].is_new)
        p[test_mask[qi]], pn[test_mask] = (
            pair_model.predict_proba(test["P"][pc])[:, 1],
            new_model.predict_proba(test["Q"][qc])[:, 1],
        )
    return p, pn


def main(selected):
    fusion.setup(SOURCES)
    source_names = SOURCES[1:]
    extras = []
    labels = []
    for name in selected:
        if name == "flank":
            extras.extend([flank_source("max"), flank_source("sum")])
            labels.extend(["flank_max", "flank_sum"])
        elif name == "mlp":
            extras.extend(mlp_sources())
            labels.extend(["mlp_prob", "mlp_hidden"])
        elif name == "krr":
            extras.append(krr_source())
            labels.append("krr")
        elif name == "asnorm":
            extras.append(asnorm_source())
            labels.append("asnorm")
    if not extras:
        raise ValueError("select at least one source: flank, mlp, krr")
    base = [fusion.parse_source(name) for name in source_names]
    validation = fusion.splits(base + extras)
    source_ix = {name: len(base) + i for i, name in enumerate(labels)}
    settings = {name: [source_ix[name]] for name in labels}
    settings["all_new_sources"] = list(source_ix.values())
    baseline_cache = pd.read_pickle(fusion.R / f"D_val_{TAG}.pkl")
    rows = []
    for name, kept in settings.items():
        for species in ("hyena", "leopard"):
            scores = []
            base_scores = []
            for seed in SEEDS:
                d = validation[seed, species]
                p, pn = crossfit_selected(d, kept, len(base))
                prediction = fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[species])
                scores.append(map5(prediction, d["label"], NEW_SHARE_V3[species]))
                baseline_d = baseline_cache["V"][seed, species]
                baseline_p, baseline_pn = baseline_cache["oof"][species, "lr", True][SEEDS.index(seed)]
                baseline_prediction = fusion.rank(
                    baseline_d, baseline_p, baseline_pn, "raw", fusion.share0(baseline_d),
                    NEW_SHARE_V3[species])
                base_scores.append(map5(baseline_prediction, baseline_d["label"], NEW_SHARE_V3[species]))
            delta = np.asarray(scores) - np.asarray(base_scores)
            rows.append(dict(model=name, species=species, map5=np.mean(scores), delta=np.mean(delta),
                             positive_seeds=int((delta > 0).sum()), per_seed=np.round(delta, 5).tolist()))
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(fusion.R / "advanced_sources_v3.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=("flank", "mlp", "krr", "asnorm"),
                        default=("flank", "mlp", "krr", "asnorm"))
    args = parser.parse_args()
    warnings.filterwarnings("default")
    main(args.models)
