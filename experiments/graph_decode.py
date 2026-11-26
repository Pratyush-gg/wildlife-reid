"""Evaluate query-graph edges and cluster-level MAP@5 decoding on V3.

Run after the sub06 fusion cache and ``python src/sift_run.py --qq`` exist:
    python experiments/graph_decode.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW, NEW_SHARE_V3, SEEDS, V3, feats, load, make_split, map5
from global_lib import t_sqrt, t_wccn

SOURCES = ["K=30", "npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers",
           "proto", "animal:lr:10:balanced"]
TAG = "D3_" + "_".join(s.replace(":", "-").replace("=", "") for s in SOURCES)


def query_similarity(gallery, queries):
    _, Zq = t_wccn(feats(gallery), feats(queries), gallery, d=1024, lam=0.3, base=t_sqrt)
    C = Zq @ Zq.T
    np.fill_diagonal(C, -np.inf)
    return C


def sift_similarity(split, queries):
    z = np.load(fusion.R / f"B_rsift_qq_{split}.npz", allow_pickle=True)
    ix = pd.Index(queries.id)
    a, b = ix.get_indexer(z["qid"]), ix.get_indexer(z["gid"])
    S = np.zeros((len(ix), len(ix)), dtype=np.float32)
    ok = (a >= 0) & (b >= 0) & (a != b)
    np.maximum.at(S, (a[ok], b[ok]), z["mutual"][ok])
    np.maximum.at(S, (b[ok], a[ok]), z["mutual"][ok])
    I = np.zeros_like(S)
    np.maximum.at(I, (a[ok], b[ok]), z["inliers"][ok])
    np.maximum.at(I, (b[ok], a[ok]), z["inliers"][ok])
    return S, I


def mutual_neighbors(C, k, threshold):
    top = np.argsort(-C, axis=1)[:, :k]
    neighbors = np.zeros(C.shape, dtype=bool)
    neighbors[np.repeat(np.arange(len(C)), k), top.ravel()] = True
    edges = neighbors & neighbors.T & (C >= threshold)
    np.fill_diagonal(edges, False)
    return edges


def chinese_whispers(edges, weights, seed=0, iterations=20):
    rows, cols = np.where(edges)
    graph = coo_matrix((weights[rows, cols], (rows, cols)), shape=edges.shape).tocsr()
    labels = np.arange(len(edges))
    rng = np.random.default_rng(seed)
    for _ in range(iterations):
        changed = False
        for node in rng.permutation(len(labels)):
            start, end = graph.indptr[node], graph.indptr[node + 1]
            adjacent, edge_weights = graph.indices[start:end], graph.data[start:end]
            if not len(adjacent):
                continue
            scores = np.bincount(labels[adjacent], weights=edge_weights, minlength=len(labels))
            best = np.flatnonzero(scores == scores.max())
            chosen = labels[rng.choice(best)]
            changed |= labels[node] != chosen
            labels[node] = chosen
        if not changed:
            break
    return labels


def decode_clusters(d, p, pn, labels, pi):
    P = d["P"]
    nq, nj = len(d["Q"]), len(d["names"])
    scores = np.zeros((nq, nj), dtype=float)
    scores[P.qi.to_numpy(), P.j.to_numpy()] = p
    odds = (pi / (1 - pi)) / (fusion.share0(d) / (1 - fusion.share0(d)))
    pred = [None] * nq
    for label in np.unique(labels):
        members = np.flatnonzero(labels == label)
        candidate = scores[members]
        pooled = 0.5 * candidate.max(0) + 0.5 * candidate.mean(0)
        present = np.any(candidate > 0, axis=0)
        new_p = expit(np.mean(logit(np.clip(pn[members], 1e-6, 1 - 1e-6))))
        ranked_scores = np.r_[np.where(present, pooled, -np.inf), new_p * odds]
        names = np.concatenate([d["names"], np.array([NEW])])
        top = np.argsort(-ranked_scores, kind="stable")[:5]
        ranked = list(names[top])
        for i in members:
            pred[i] = ranked
    return pred


def diffuse(d, p, pn, adjacency, pi, steps=3, restart=0.5):
    P = d["P"]
    nq, nj = len(d["Q"]), len(d["names"])
    scores = np.zeros((nq, nj), dtype=float)
    scores[P.qi.to_numpy(), P.j.to_numpy()] = p
    base, new = scores.copy(), pn.copy()
    for _ in range(steps):
        scores = restart * base + (1 - restart) * adjacency @ scores
        new = restart * pn + (1 - restart) * adjacency @ new
    odds = (pi / (1 - pi)) / (fusion.share0(d) / (1 - fusion.share0(d)))
    ranked_scores = np.column_stack([scores, new * odds])
    names = np.concatenate([d["names"], np.array([NEW])])
    top = np.argsort(-ranked_scores, axis=1, kind="stable")[:, :5]
    return [list(names[row]) for row in top]


def score_graph(d, p, pn, edges, weights, species, seed):
    y = d["label"]
    pi = NEW_SHARE_V3[species]
    baseline = fusion.rank(d, p, pn, "raw", fusion.share0(d), pi)
    ncomp, cc = connected_components(coo_matrix(edges), directed=False)
    cw = chinese_whispers(edges, weights, seed)
    variants = {
        "baseline": baseline,
        "components": decode_clusters(d, p, pn, cc, pi),
        "chinese_whispers": decode_clusters(d, p, pn, cw, pi),
    }
    degree = edges.sum(1)
    variants["diffusion"] = diffuse(d, p, pn, edges / np.maximum(degree[:, None], 1), pi)
    stats = {}
    ids = d["group"]
    targets = d["label"]
    i, j = np.where(np.triu(edges, 1))
    stats["edges"] = len(i)
    stats["identity_edge_precision"] = np.mean(ids[i] == ids[j]) if len(i) else np.nan
    stats["label_edge_precision"] = np.mean(targets[i] == targets[j]) if len(i) else np.nan
    stats["linked_fraction"] = np.mean(degree > 0)
    stats["mean_degree"] = degree.mean()
    stats["components"] = ncomp
    scores = {name: map5(pred, y, pi) for name, pred in variants.items()}
    return scores, stats


def main():
    fusion.setup(SOURCES)
    cache = pd.read_pickle(fusion.R / f"D_val_{TAG}.pkl")
    V, oof = cache["V"], cache["oof"]
    rows = []
    tr, te, _, _ = load()
    for seed in SEEDS:
        gallery, query = make_split(seed, **V3)
        for species in ("hyena", "leopard"):
            q = query[query.species == species].reset_index(drop=True)
            g = gallery[gallery.species == species]
            C = query_similarity(g, q)
            smut, sinl = sift_similarity(f"seed{seed}", q)
            sift_edges = (smut >= 10) | (sinl >= 8)
            np.fill_diagonal(sift_edges, False)
            d = V[seed, species]
            p, pn = oof[species, "lr", True][SEEDS.index(seed)]
            for k in (3, 5):
                for threshold in (0.72, 0.75, 0.78):
                    wccn_edges = mutual_neighbors(C, k, threshold)
                    edges = wccn_edges | sift_edges
                    weights = np.maximum(C, 0) + smut / 10 + sinl / 8
                    score, stats = score_graph(d, p, pn, edges, weights, species, seed)
                    for method, value in score.items():
                        rows.append(dict(seed=seed, species=species, k=k, threshold=threshold, method=method,
                                         map5=value, **stats))
    result = pd.DataFrame(rows)
    baseline = result[result.method == "baseline"][["seed", "species", "k", "threshold", "map5"]]
    baseline = baseline.rename(columns={"map5": "baseline_map5"})
    result = result.merge(baseline, on=["seed", "species", "k", "threshold"])
    result["delta"] = result.map5 - result.baseline_map5
    summary = result.groupby(["species", "k", "threshold", "method"]).agg(
        map5=("map5", "mean"), delta=("delta", "mean"), better_seeds=("delta", lambda x: int((x > 0).sum())),
        edges=("edges", "mean"), identity_edge_precision=("identity_edge_precision", "mean"),
        label_edge_precision=("label_edge_precision", "mean"),
        linked_fraction=("linked_fraction", "mean"), mean_degree=("mean_degree", "mean"),
        components=("components", "mean"))
    print(summary.round(4).to_string())
    test_rows = []
    for species in ("hyena", "leopard"):
        g = tr[tr.species == species]
        q = te[te.species == species].reset_index(drop=True)
        C = query_similarity(g, q)
        smut, sinl = sift_similarity("test", q)
        sift_edges = (smut >= 10) | (sinl >= 8)
        np.fill_diagonal(sift_edges, False)
        for k in (3, 5):
            for threshold in (0.72, 0.75, 0.78):
                edges = mutual_neighbors(C, k, threshold) | sift_edges
                degree = edges.sum(1)
                test_rows.append(dict(species=species, k=k, threshold=threshold, edges=int(np.triu(edges, 1).sum()),
                                      linked_fraction=np.mean(degree > 0), mean_degree=degree.mean()))
    print("\nV3 validation vs test query-graph coverage:")
    val_coverage = result.drop_duplicates(["seed", "species", "k", "threshold"]).groupby(
        ["species", "k", "threshold"])[["edges", "linked_fraction", "mean_degree"]].mean()
    test_coverage = pd.DataFrame(test_rows).set_index(["species", "k", "threshold"])
    print(val_coverage.add_prefix("V3_").join(test_coverage.add_prefix("test_")).round(4).to_string())
    result.to_csv(fusion.R / "graph_decode_v3.csv", index=False)
    summary.to_csv(fusion.R / "graph_decode_v3_summary.csv")


if __name__ == "__main__":
    main()
