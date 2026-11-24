"""Evaluate gallery-photo distinctiveness on sub06's fixed candidates and V3 folds."""
import os
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[variable] = "2"

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fusion
from common import NEW, NEW_SHARE_V3, SEEDS, V3, feats, load, make_split, map5
from global_lib import t_sqrt, t_wccn

SUB06 = "D3_K30_npz-A_best_pairs-B_rsift_wide-mutual_pairs-B_rsift_wide-inliers_proto_animal-lr-10-balanced"


def photo_background(embeddings, codes):
    """For each gallery photo, average its best matches to five distinct other animals."""
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
    k = min(5, len(starts) - 1)
    if k == 0:
        return np.zeros(len(codes), dtype=embeddings.dtype)
    gallery = embeddings[order].T
    background = np.empty(len(codes), dtype=embeddings.dtype)
    for i in range(0, len(codes), 256):
        batch = embeddings[i:i + 256]
        best = np.maximum.reduceat(batch @ gallery, starts, axis=1)
        best[np.arange(len(batch)), codes[i:i + len(batch)]] = -np.inf
        background[i:i + len(batch)] = np.partition(best, -k, axis=1)[:, -k:].mean(axis=1)
    return background


def add_scores(seed, gallery, queries, data):
    names, codes = np.unique(gallery.identity, return_inverse=True)
    np.testing.assert_array_equal(names, data["names"])
    np.testing.assert_array_equal(queries.id.to_numpy(), data["ids"])
    x = feats(gallery)
    wg, _ = t_wccn(x, x[:1], gallery, d=1024, lam=0.3, base=t_sqrt)
    background = photo_background(wg, codes)
    raw = fusion.src_npz("A_best")(f"seed{seed}", gallery, queries)
    order = np.argsort(codes, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(codes[order])) + 1]
    np.testing.assert_allclose(np.maximum.reduceat(raw[:, order], starts, axis=1), data["prim"])
    adjusted = np.maximum.reduceat((raw - 0.5 * background)[:, order], starts, axis=1)

    p, q = data["P"].copy(), data["Q"].copy()
    qi = p.qi.to_numpy()
    p["adjusted_wccn"] = adjusted[qi, p.j.to_numpy()]
    top = np.full(len(q), -np.inf)
    np.maximum.at(top, qi, p.adjusted_wccn.to_numpy())
    q["best_adjusted_wccn"] = top
    p["best_adjusted_wccn"] = top[qi]
    return dict(data, P=p, Q=q)


def compare(seed, species, data, previous, candidate):
    pi = NEW_SHARE_V3[species]
    truth = data["label"]
    base, changed = [np.asarray(fusion.rank(data, *p, "raw", fusion.share0(data), pi))
                     for p in (previous, candidate)]
    base_map, new_map = [map5(r.tolist(), truth, pi) for r in (base, changed)]
    recip = 1 / np.arange(1, 6)
    delta = (changed == truth[:, None]) @ recip - (base == truth[:, None]) @ recip
    known = truth != NEW
    known_gain = (1 - pi) * delta[known].mean()
    new_gain = pi * delta[~known].mean()
    np.testing.assert_allclose(new_map - base_map, known_gain + new_gain, atol=1e-12)
    before, after = base[:, 0], changed[:, 0]
    gained = (after == truth) & (before != truth)
    lost = (before == truth) & (after != truth)
    return dict(seed=seed, species=species, baseline=base_map, model=new_map, delta=new_map - base_map,
                known_gain=known_gain, new_gain=new_gain, improved=(delta > 0).sum(),
                worsened=(delta < 0).sum(), gained_first=gained.sum(), lost_first=lost.sum(),
                new_to_true_known=(gained & (before == NEW)).sum(),
                lookalike_to_true_known=(gained & known & (before != NEW)).sum(),
                known_to_true_new=(gained & ~known).sum(),
                true_known_to_new=(lost & (after == NEW)).sum(),
                true_known_to_lookalike=(lost & known & (after != NEW)).sum(),
                true_new_to_known=(lost & ~known).sum())


def main():
    start = time.perf_counter()
    cache = pd.read_pickle(fusion.R / f"D_val_{SUB06}.pkl")
    rows = []
    for i, seed in enumerate(SEEDS):
        gallery, queries = make_split(seed, **V3)
        for sp in fusion.SPECIES:
            d = cache["V"][seed, sp]
            trial = add_scores(seed, gallery[gallery.species == sp], queries[queries.species == sp], d)
            row = compare(seed, sp, d, cache["oof"][sp, "lr", True][i], fusion.crossfit(trial))
            rows.append(row)
            print(f"seed {seed} {sp}: {row['delta']:+.6f}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(fusion.R / "gallery_distinctiveness.csv", index=False)
    weights = load()[1].species.value_counts(normalize=True)
    pooled = (results.pivot(index="seed", columns="species", values="delta") * weights).sum(axis=1)
    print("Weighted changes:", pooled.round(6).to_list())
    print(f"Mean {pooled.mean():+.6f}, positive on {(pooled > 0).sum()}/{len(pooled)}, "
          f"elapsed {time.perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
