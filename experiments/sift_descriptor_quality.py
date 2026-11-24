"""Two-seed pilot for learning local match quality from labeled gallery encounters."""
import argparse
import os
import sys
import time
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fusion
from common import SEEDS, V3, _encounters, feats, make_split
from gallery_distinctiveness import SUB06, compare
from sift_match import RANSAC_ITERS, Store, _dist, _nn2


def matches(store, a, b):
    xy, da = store.get(a)
    uv, db = store.get(b)
    if min(len(da), len(db)) == 0:
        return xy[:0], uv[:0], np.empty((0, 128), dtype=np.float32)
    # The sub06 cache computes the matrix product in sorted image-ID order.
    similarity = da @ db.T if a < b else (db @ da.T).T
    ab, x, y = _nn2(similarity, 1)
    ba, u, v = _nn2(similarity, 0)
    forward = _dist(x) / np.maximum(_dist(y), 1e-6) < 0.8
    backward = _dist(u) / np.maximum(_dist(v), 1e-6) < 0.8
    q = np.flatnonzero(forward & backward[ab] & (ba[ab] == np.arange(len(ab))))
    g = ab[q]
    return xy[q], uv[g], np.abs(da[q] - db[g])


def training_pairs(gallery, rng):
    x = fusion.norm(feats(gallery))
    enc = _encounters(gallery, V3["encounter_c"])
    ids = gallery.identity.to_numpy()
    positives, negatives = set(), set()
    for ident, rows in gallery.groupby("identity").indices.items():
        anchors = rng.choice(rows, size=min(4, len(rows)), replace=False)
        for a, scores in zip(anchors, x[anchors] @ x.T):
            other = rows[enc[rows] != enc[a]]
            if len(other):
                b = other[scores[other].argmax()]
                positives.add(tuple(sorted((a, b))))
            b = np.where(ids != ident, scores, -np.inf).argmax()
            negatives.add(tuple(sorted((a, b))))
    return sorted(positives), sorted(negatives)


def fit_quality(gallery, store, seed):
    rng = np.random.default_rng(seed)
    photo_ids = gallery.id.to_numpy()
    positives, negatives = training_pairs(gallery, rng)
    examples, labels = [], []
    for label, pairs in ((1, positives), (0, negatives)):
        for i, j in pairs:
            xy, uv, differences = matches(store, photo_ids[i], photo_ids[j])
            if label:
                if len(xy) < 6:
                    continue
                model, mask = cv2.estimateAffine2D(xy, uv, method=cv2.RANSAC,
                                                    ransacReprojThreshold=10, maxIters=RANSAC_ITERS)
                if model is None:
                    continue
                keep = mask.ravel().astype(bool)
                if min(len(np.unique(points[keep], axis=0)) for points in (xy, uv)) < 6:
                    continue
                differences = differences[keep]
            if len(differences):
                pick = rng.choice(len(differences), min(12, len(differences)), replace=False)
                examples.append(differences[pick])
                labels.extend([label] * len(pick))
    counts = np.bincount(labels, minlength=2)
    if min(counts) == 0:
        raise ValueError(f"Insufficient gallery training correspondences: {counts}")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000))
    return model.fit(np.vstack(examples), labels), counts


def select_photos(pairs, seed, sp, gallery, data):
    # The choice of photo and identity is identical in both arms and label-free for the query.
    p = data["P"]
    eligible = p["rank"].to_numpy() < 10
    candidates = pd.DataFrame(dict(qid=data["ids"][p.qi[eligible]], identity=data["names"][p.j[eligible]],
                                   row=np.flatnonzero(eligible)))
    subset = pairs[pairs.qid.isin(data["ids"])].copy()
    subset["identity"] = gallery.set_index("id").identity.loc[subset.gid].to_numpy()
    chosen = subset.merge(candidates, on=["qid", "identity"], validate="many_to_one")
    with np.load(fusion.R / f"A_best_seed{seed}.npz", allow_pickle=True) as z:
        i = fusion._index(z[f"{sp}_qid"], chosen.qid)
        j = fusion._index(z[f"{sp}_gid"], chosen.gid)
        chosen["wccn"] = z[f"{sp}_S"][i, j]
    chosen = chosen.sort_values(["mutual", "wccn", "gid"], ascending=[False, False, True])
    return chosen.drop_duplicates("row").sort_values("row")


def with_score(data, values, feature):
    p, q = data["P"].copy(), data["Q"].copy()
    qi = p.qi.to_numpy()
    top = np.zeros(len(q))
    p[feature] = np.log1p(values)
    np.maximum.at(top, qi, p[feature].to_numpy())
    q["best_" + feature] = top
    p["best_" + feature] = top[qi]
    return dict(data, P=p, Q=q)


def run(seed, sp, cache, gallery, pairs, store):
    d = cache["V"][seed, sp]
    model, labels = fit_quality(gallery, store, seed)
    chosen = select_photos(pairs, seed, sp, gallery, d)
    print(f"seed {seed} {sp}: {labels[1]} positive / {labels[0]} negative keypoints, "
          f"{len(chosen)} query-gallery pairs", flush=True)
    counts, weighted = np.zeros(len(d["P"])), np.zeros(len(d["P"]))
    for row in chosen.itertuples(index=False):
        _, _, diff = matches(store, row.qid, row.gid)
        if len(diff) != row.mutual:
            raise ValueError(f"Mutual match count differs for {row.qid} and {row.gid}")
        counts[row.row] = len(diff)
        weighted[row.row] = model.predict_proba(diff)[:, 1].sum()

    control = with_score(d, counts, "selected_mutual")
    trial = with_score(control, weighted, "weighted_mutual")
    base = cache["oof"][sp, "lr", True][SEEDS.index(seed)]
    results = []
    for arm, data in (("count", control), ("learned", trial)):
        result = compare(seed, sp, d, base, fusion.crossfit(data))
        results.append(dict(result, arm=arm, photo_pairs=len(chosen), positive_points=labels[1],
                            negative_points=labels[0]))
    print(f"seed {seed} {sp}: count {results[0]['delta']:+.6f}, learned {results[1]['delta']:+.6f}", flush=True)
    return results


def main(seeds):
    cv2.setNumThreads(1)
    start = time.perf_counter()
    cache = pd.read_pickle(fusion.R / f"D_val_{SUB06}.pkl")
    store = Store(max_cached=128)
    for seed in seeds:
        gallery, _ = make_split(seed, **V3)
        with np.load(fusion.R / f"B_rsift_wide_seed{seed}.npz") as z:
            mutual = z["mutual"]
            use = mutual > 0
            pairs = pd.DataFrame(dict(qid=z["qid"][use], gid=z["gid"][use], mutual=mutual[use]))
        rows = []
        for sp in fusion.SPECIES:
            rows.extend(run(seed, sp, cache, gallery[gallery.species == sp], pairs, store))
        pd.DataFrame(rows).to_csv(fusion.R / f"sift_quality_seed{seed}.csv", index=False)
    print(f"Elapsed {time.perf_counter() - start:.1f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=[0, 1])
    main(parser.parse_args().seeds)
