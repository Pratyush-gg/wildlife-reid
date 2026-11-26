"""Re-score borderline SIFT pairs with constrained similarity geometry.

Run after the sub06 SIFT-wide caches:
    python experiments/sift_geometry.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW_SHARE_V3, SEEDS, load, map5
from sift_match import Store, _nn2
from sklearn.cluster import MiniBatchKMeans

BASE_SOURCES = ["K=30", "npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers",
                "proto", "animal:lr:10:balanced"]
BASE_TAG = "D3_" + "_".join(s.replace(":", "-").replace("=", "") for s in BASE_SOURCES)
GEOMETRY = ("similarity_inliers", "similarity_valid", "spread", "centrality",
            "scale_deviation", "rotation_deviation", "median_residual", "idf_mutual")


def _spread(cv2, points, all_points):
    if len(points) < 3:
        return 0.0
    extent = np.maximum(np.ptp(all_points, axis=0), 1.0)
    area = max(float(cv2.contourArea(cv2.convexHull(points.astype(np.float32)))), 0.0)
    return area / float(extent[0] * extent[1])


def _geometry(store, cv2, qid, gid, vocabulary=None, idf=None, word_cache=None):
    qxy, qd = store.get(qid)
    gxy, gd = store.get(gid)
    zero = {name: 0.0 for name in GEOMETRY}
    if not len(qd) or not len(gd):
        return zero
    S = qd @ gd.T
    jf, s1f, s2f = _nn2(S, 1)
    jb, s1b, s2b = _nn2(S, 0)
    dist = lambda s: np.sqrt(np.maximum(2 - 2 * s, 0))
    rf = dist(s1f) / np.maximum(dist(s2f), 1e-6)
    rb = dist(s1b) / np.maximum(dist(s2b), 1e-6)
    forward, backward = rf < 0.8, rb < 0.8
    mutual = forward & (jb[jf] == np.arange(len(forward))) & (rb[jf] < 0.8)
    matches = np.concatenate([
        np.column_stack([np.flatnonzero(forward), jf[forward]]),
        np.column_stack([jb[backward], np.flatnonzero(backward)]),
    ])
    if not len(matches):
        return zero
    matches = np.unique(matches, axis=0)
    src, dst = qxy[matches[:, 0]], gxy[matches[:, 1]]
    M, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=10.0, maxIters=2000)
    if M is None or inlier_mask is None:
        return zero
    inliers = inlier_mask.ravel().astype(bool)
    if not inliers.any():
        return zero
    scale = float(np.hypot(M[0, 0], M[1, 0]))
    rotation = float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
    valid = 0.4 <= scale <= 2.5 and abs(rotation) <= 45
    src_in, dst_in = src[inliers], dst[inliers]
    mapped = src_in @ M[:, :2].T + M[:, 2]
    residual = float(np.median(np.linalg.norm(mapped - dst_in, axis=1)))
    hull = min(_spread(cv2, src_in, qxy), _spread(cv2, dst_in, gxy))
    center_distances = []
    for inlier_points, all_points in ((src_in, qxy), (dst_in, gxy)):
        center = (all_points.min(0) + all_points.max(0)) / 2
        diagonal = max(float(np.linalg.norm(all_points.max(0) - all_points.min(0))), 1.0)
        center_distances.append(np.mean(np.linalg.norm(inlier_points - center, axis=1)) / diagonal)
    weighted_matches = 0.0
    if vocabulary is not None and mutual.any():
        q_words, g_words = word_cache(qid), word_cache(gid)
        q_indices = np.flatnonzero(mutual)
        g_indices = jf[mutual]
        weighted_matches = float(np.mean(idf[q_words[q_indices]] + idf[g_words[g_indices]]) *
                                 len(q_indices))
    return {
        "similarity_inliers": float(inliers.sum() if valid else 0),
        "similarity_valid": float(valid),
        "spread": float(hull),
        "centrality": float(np.mean(center_distances)),
        "scale_deviation": float(abs(np.log(max(scale, 1e-6)))),
        "rotation_deviation": float(abs(rotation)),
        "median_residual": residual,
        "idf_mutual": weighted_matches,
    }


def fit_vocabulary(store, clusters=256, seed=0):
    tr = load()[0]
    rng = np.random.default_rng(seed)
    sample_ids = rng.choice(tr.id.to_numpy(), size=min(600, len(tr)), replace=False)
    samples = []
    for image_id in sample_ids:
        descriptors = store.get(image_id)[1]
        if len(descriptors):
            selected = rng.choice(len(descriptors), size=min(160, len(descriptors)), replace=False)
            samples.append(descriptors[selected])
    model = MiniBatchKMeans(n_clusters=clusters, batch_size=4096, max_iter=100, n_init=3,
                            random_state=seed).fit(np.vstack(samples))
    cache = {}

    def word_ids(image_id):
        if image_id not in cache:
            descriptors = store.get(image_id)[1]
            cache[image_id] = (model.predict(descriptors).astype(np.int32) if len(descriptors)
                               else np.empty(0, dtype=np.int32))
        return cache[image_id]

    identity_words = {}
    for row in tr[["id", "identity"]].itertuples(index=False):
        words = word_ids(row.id)
        identity_words.setdefault(row.identity, set()).update(np.unique(words).tolist())
    df = np.zeros(clusters, dtype=np.int64)
    for words in identity_words.values():
        df[list(words)] += 1
    return model, np.log((len(identity_words) + 1) / (df + 1)), word_ids


def extract(splits, idf_clusters=256):
    import cv2

    cv2.setRNGSeed(0)
    store = Store("root")
    vocabulary, idf, word_cache = (fit_vocabulary(store, idf_clusters)
                                    if idf_clusters else (None, None, None))
    if vocabulary is not None:
        print(f"fitted {idf_clusters}-word SIFT vocabulary", flush=True)
    for split in splits:
        source = np.load(fusion.R / f"B_rsift_wide_{split}.npz")
        selected = (source["mutual"] >= 3) & (source["mutual"] <= 9)
        qid, gid = source["qid"][selected], source["gid"][selected]
        print(f"{split}: recalculating geometry for {len(qid)} borderline pairs", flush=True)
        values = {name: np.zeros(len(qid), dtype=np.float32) for name in GEOMETRY}
        frame = pd.DataFrame({"qid": qid, "gid": gid}).groupby("qid", sort=False).indices
        for query, positions in frame.items():
            for position in positions:
                result = _geometry(store, cv2, query, gid[position], vocabulary, idf, word_cache)
                for name in GEOMETRY:
                    values[name][position] = result[name]
        np.savez(fusion.R / f"B_rsift_geometry_{split}.npz", qid=qid, gid=gid, **values)
        print(f"  wrote {len(qid)} pairs", flush=True)


def geometry_source(feature):
    def source(split, g, q):
        z = np.load(fusion.R / f"B_rsift_geometry_{split}.npz")
        qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
        keep = (qi >= 0) & (gi >= 0)
        S = np.zeros((len(q), len(g)), dtype=np.float32)
        np.maximum.at(S, (qi[keep], gi[keep]), z[feature][keep])
        return S
    source.__name__ = f"sift_geometry_{feature}"
    return source


def evaluate():
    from advanced_sources import crossfit_selected

    fusion.setup(BASE_SOURCES)
    base_cache = pd.read_pickle(fusion.R / f"D_val_{BASE_TAG}.pkl")
    base_sources = [fusion.parse_source(name) for name in BASE_SOURCES[1:]]
    geometry_sources = [geometry_source(name) for name in GEOMETRY]
    validation = fusion.splits(base_sources + geometry_sources)
    rows = []
    first_extra = len(base_sources)
    for feature_index, feature in enumerate(GEOMETRY):
        source_index = first_extra + feature_index
        for species in ("hyena", "leopard"):
            deltas = []
            scores = []
            for seed in SEEDS:
                d = validation[seed, species]
                p, pn = crossfit_selected(d, [source_index], first_extra)
                pred = fusion.rank(d, p, pn, "raw", fusion.share0(d), NEW_SHARE_V3[species])
                score = map5(pred, d["label"], NEW_SHARE_V3[species])
                bd = base_cache["V"][seed, species]
                bp, bpn = base_cache["oof"][species, "lr", True][SEEDS.index(seed)]
                bpred = fusion.rank(bd, bp, bpn, "raw", fusion.share0(bd), NEW_SHARE_V3[species])
                baseline = map5(bpred, bd["label"], NEW_SHARE_V3[species])
                scores.append(score)
                deltas.append(score - baseline)
            rows.append(dict(feature=feature, species=species, map5=np.mean(scores),
                             delta=np.mean(deltas), better_seeds=int((np.asarray(deltas) > 0).sum()),
                             per_seed=np.round(deltas, 5).tolist()))
    result = pd.DataFrame(rows)
    print(result.to_string(index=False))
    result.to_csv(fusion.R / "sift_geometry_v3.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--idf-clusters", type=int, default=256, help="0 disables the visual-word IDF feature")
    parser.add_argument("--splits", nargs="+", default=[f"seed{s}" for s in SEEDS])
    args = parser.parse_args()
    if args.count:
        for split in args.splits:
            z = np.load(fusion.R / f"B_rsift_wide_{split}.npz")
            print(f"{split}: {int(((z['mutual'] >= 3) & (z['mutual'] <= 9)).sum())} borderline pairs")
        raise SystemExit(0)
    if not args.eval_only:
        extract(args.splits, args.idf_clusters)
    evaluate()
