"""Validate geometry-guided RootSIFT promotions on sub06. Run with --all for the five-seed experiment."""
import argparse
import os
import sys
import zlib
from functools import lru_cache
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import cv2
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import fusion
from common import D, NEW, NEW_SHARE_V3, SEEDS, map5
from sift_match import RANSAC_ITERS, Store, _dist, _nn2

R = fusion.R
SUB06 = "D3_K30_npz-A_best_pairs-B_rsift_wide-mutual_pairs-B_rsift_wide-inliers_proto_animal-lr-10-balanced"
TEST_COUNTS = {"hyena": 1217, "leopard": 1574}
RADIUS = 12.0
NO_PROMOTION = 501  # each image has at most 500 keypoints


def distinct_pairs(q, g, similarity, qpoint, gpoint):
    """Count co-located SIFT orientations as one physical point on each side."""
    used_q, used_g, kept = set(), set(), []
    for i in np.argsort(-similarity[q, g], kind="stable"):
        a, b = qpoint[q[i]], gpoint[g[i]]
        if a not in used_q and b not in used_g:
            kept.append(i)
            used_q.add(a)
            used_g.add(b)
    return np.asarray(kept, dtype=int)


def guided_count(sim, projected, gallery_xy, qpoint, gpoint):
    near = cdist(projected, gallery_xy, "sqeuclidean") <= RADIUS ** 2
    local = np.where(near, sim, -np.inf)
    gf, f1, f2 = _nn2(local, 1)
    qb, b1, b2 = _nn2(local, 0)
    forward = (near.sum(1) >= 2) & (_dist(f1) < 0.8 * _dist(f2))
    backward = (near.sum(0) >= 2) & (_dist(b1) < 0.8 * _dist(b2))
    q = np.flatnonzero(forward & backward[gf] & (qb[gf] == np.arange(len(gf))))
    return len(distinct_pairs(q, gf[q], sim, qpoint, gpoint))


def guided_pair(qxy, qdesc, gxy, gdesc, shuffle_seed):
    """Return the original mutual count and independent new support under real and shuffled geometry."""
    if min(len(qxy), len(gxy)) < 2:
        return 0, 0, 0
    sim = qdesc @ gdesc.T
    gf, f1, f2 = _nn2(sim, 1)
    qb, b1, b2 = _nn2(sim, 0)
    forward = _dist(f1) < 0.8 * np.maximum(_dist(f2), 1e-6)
    backward = _dist(b1) < 0.8 * np.maximum(_dist(b2), 1e-6)
    anchors = np.flatnonzero(forward & backward[gf] & (qb[gf] == np.arange(len(gf))))
    n = len(anchors)
    if n < 3:
        return n, 0, 0

    qpoint = np.unique(qxy, axis=0, return_inverse=True)[1]
    gpoint = np.unique(gxy, axis=0, return_inverse=True)[1]
    anchors = anchors[distinct_pairs(anchors, gf[anchors], sim, qpoint, gpoint)]
    if len(anchors) < 3:
        return n, 0, 0
    transform, inliers = cv2.estimateAffinePartial2D(
        qxy[anchors], gxy[gf[anchors]], method=cv2.RANSAC,
        ransacReprojThreshold=10.0, maxIters=RANSAC_ITERS)
    if transform is None or not np.isfinite(transform).all() or inliers.sum() < 3:
        return n, 0, 0

    # Exclude both endpoints of every original forward OR backward accepted match.
    old_q = np.r_[np.flatnonzero(forward), qb[backward]]
    old_g = np.r_[gf[forward], np.flatnonzero(backward)]
    q = np.flatnonzero(~np.isin(qpoint, qpoint[old_q]))
    g = np.flatnonzero(~np.isin(gpoint, gpoint[old_g]))
    if min(len(q), len(g)) < 2:
        return n, 0, 0
    projected = qxy[q] @ transform[:, :2].T + transform[:, 2]
    remaining = sim[np.ix_(q, g)]
    real = guided_count(remaining, projected, gxy[g], qpoint[q], gpoint[g])
    shuffled_g = np.random.default_rng(shuffle_seed).permutation(g)
    shuffled = guided_count(remaining, projected, gxy[shuffled_g], qpoint[q], gpoint[shuffled_g])
    return n, real, shuffled


def eligible_photos(seed, sp, ids, meta, pairs):
    """Choose up to two gallery photos per identity using only sub06 inputs."""
    df = pairs.loc[pairs.qid.isin(ids)].copy()
    df["identity"] = meta.identity.loc[df.gid].to_numpy()
    qview = meta.family.loc[df.qid].to_numpy()
    df = df.loc[(qview != "") & (qview == meta.family.loc[df.gid].to_numpy())].copy()
    with np.load(R / f"A_best_seed{seed}.npz", allow_pickle=True) as z:
        qi = fusion._index(z[f"{sp}_qid"], df.qid)
        gi = fusion._index(z[f"{sp}_gid"], df.gid)
        df["wccn"] = z[f"{sp}_S"][qi, gi]
    df.sort_values(["mutual", "wccn", "gid"], ascending=[False, False, True], inplace=True)
    photos = {}
    for a in df.groupby(["qid", "identity"], sort=False).head(2).itertuples():
        photos.setdefault((a.qid, a.identity), []).append((a.gid, a.mutual))
    return photos


def support(ids, ranks, photos, match):
    # Channels: real / shuffled. Each entry is the best photo of the candidate.
    scores = np.full((len(ids), 3, 2), -1, dtype=int)
    for i, (qid, row) in enumerate(zip(ids, ranks)):
        if row[0] != NEW:
            continue
        for j, animal in enumerate(row[1:4]):
            for gid, expected in photos.get((qid, animal), ()):
                n, real, shuffled = match(qid, gid)
                if n != expected:
                    raise ValueError(f"sub06 mutual count differs for {qid}, {gid}: {n} vs {expected}")
                scores[i, j] = np.maximum(scores[i, j], (real, shuffled))
    return scores


def proposals(scores, ranks):
    """Propose at most one promotion per query; abstain on ties or zero support."""
    best = scores.max(1)
    unique = ((scores == best[:, None]).sum(1) == 1) & (best > 0)
    proposed = ranks.copy()
    for i in np.flatnonzero(unique):
        j = scores[i].argmax() + 1
        proposed[i, 0] = ranks[i, j]
        proposed[i, 1:j + 1] = ranks[i, :j]
    return np.where(unique, best, 0), proposed


def rr(ranks, truth):
    return ((ranks == truth[:, None]) / np.arange(1, 6)).sum(1)


def threshold(counts, delta, truth, pi):
    """Maximize the weighted training-fold gain; choose the stricter rule on ties."""
    new = truth == NEW
    weights = np.where(new, pi / new.sum(), (1 - pi) / (~new).sum())
    gains = np.bincount(counts, weights=weights * delta, minlength=NO_PROMOTION + 1)
    cumulative = np.cumsum(gains[::-1])[::-1]
    best = np.flatnonzero(cumulative[1:] >= cumulative[1:].max() - 1e-12)
    return int(best[-1] + 1)


def evaluate_species(seed, sp, cache, meta, pairs, match):
    d = cache["V"][seed, sp]
    pi = NEW_SHARE_V3[sp]
    p, pn = cache["oof"][sp, "lr", True][SEEDS.index(seed)]
    rank = lambda data, p, pn: np.asarray(fusion.rank(data, p, pn, "raw", fusion.share0(data), pi))
    base = rank(d, p, pn)
    photos = eligible_photos(seed, sp, d["ids"], meta, pairs)
    scores = support(d["ids"], base, photos, match)
    truth = d["label"]
    eligible = scores[:, :, 0] >= 0
    is_true = base[:, 1:4] == truth[:, None]
    controls = []
    for group, mask in (("true", is_true), ("wrong_known", ~is_true & (truth != NEW)[:, None]),
                        ("new", np.broadcast_to((truth == NEW)[:, None], eligible.shape))):
        real, shuffled = scores[eligible & mask].sum(0)
        controls.append(dict(seed=seed, species=sp, group=group, candidates=int((eligible & mask).sum()),
                             real=int(real), shuffled=int(shuffled)))

    # Train thresholds on inner OOF predictions. Outer identities cannot affect that fit.
    decisions = np.zeros((len(base), 2), dtype=bool)
    cutoffs = [[], []]
    held = [proposals(scores[:, :, k], base) for k in range(2)]
    for train, test in GroupKFold(5).split(base, groups=d["group"]):
        inner = fusion.subset(d, np.isin(np.arange(len(base)), train))
        inner_base = rank(inner, *fusion.crossfit(inner))
        inner_scores = support(inner["ids"], inner_base, photos, match)
        for k, (counts, _) in enumerate(held):
            strength, changed = proposals(inner_scores[:, :, k], inner_base)
            delta = rr(changed, inner["label"]) - rr(inner_base, inner["label"])
            cutoff = threshold(strength, delta, inner["label"], pi)
            cutoffs[k].append(cutoff)
            decisions[test, k] = counts[test] >= cutoff

    results = []
    baseline = map5(base.tolist(), truth, pi)
    new = truth == NEW
    for k, name in enumerate(("real", "shuffled")):
        active = decisions[:, k]
        ranked = np.where(active[:, None], held[k][1], base)
        delta = rr(ranked, truth) - rr(base, truth)
        score = map5(ranked.tolist(), truth, pi)
        known_gain = (1 - pi) * delta[~new].mean()
        new_gain = pi * delta[new].mean()
        assert np.isclose(score - baseline, known_gain + new_gain)
        results.append(dict(seed=seed, species=sp, geometry=name, baseline=baseline, score=score,
                            delta=score - baseline, eligible=eligible.any(1).sum(), promoted=active.sum(),
                            improved=(delta > 0).sum(), worsened=(delta < 0).sum(),
                            known_gain=known_gain, new_gain=new_gain, thresholds=" ".join(map(str, cutoffs[k]))))
    return results, controls


def pilot_passes(controls):
    totals = pd.DataFrame(controls).groupby("group")[["candidates", "real", "shuffled"]].sum()
    lift = (totals.real - totals.shuffled) / totals.candidates
    print("Seed 0 mean extra matches, real minus shuffled:", lift.round(3).to_dict(), flush=True)
    return lift.notna().all() and lift["true"] > max(0, lift["wrong_known"], lift["new"])


def main(all_seeds):
    cv2.setNumThreads(1)
    cache = pd.read_pickle(R / f"D_val_{SUB06}.pkl")
    meta = pd.read_csv(D / "train.csv").set_index("id")
    view = meta.viewpoint.fillna("")
    meta["family"] = np.select([view.str.contains("left"), view.str.contains("right")], ["L", "R"], default=view)
    store = Store()

    @lru_cache(None)
    def match(qid, gid):
        seed = zlib.crc32(f"{qid}/{gid}".encode())
        return guided_pair(*store.get(qid), *store.get(gid), seed)

    results, controls = [], []
    for seed in SEEDS if all_seeds else (0,):
        with np.load(R / f"B_rsift_wide_seed{seed}.npz") as z:
            mutual = z["mutual"]
            mask = (mutual >= 3) & (mutual <= 9)
            pairs = pd.DataFrame(dict(qid=z["qid"][mask], gid=z["gid"][mask], mutual=mutual[mask]))
        for sp in TEST_COUNTS:
            res, ctrl = evaluate_species(seed, sp, cache, meta, pairs, match)
            results.extend(res)
            controls.extend(ctrl)
            print(f"seed {seed} {sp}, real {res[0]['delta']:+.5f}, shuffled {res[1]['delta']:+.5f}", flush=True)
        # Per-seed files also let a pilot rerun coexist with a previous full evaluation.
        pd.DataFrame(results[-4:]).to_csv(R / f"guided_scores_seed{seed}.csv", index=False)
        pd.DataFrame(controls[-6:]).to_csv(R / f"guided_control_seed{seed}.csv", index=False)
        if seed == 0 and not pilot_passes(controls):
            print("Stop: seed 0 spatial control failed.")
            break

    scores = pd.DataFrame(results)
    scores["weighted_delta"] = scores.delta * scores.species.map(TEST_COUNTS) / sum(TEST_COUNTS.values())
    combined = scores.groupby(["seed", "geometry"]).weighted_delta.sum().unstack()
    print(combined.round(6).to_string())
    passed = len(combined) == len(SEEDS) and combined.real.mean() >= 0.005 and (combined.real > 0).sum() >= 4
    passed = passed and combined.real.mean() > combined.shuffled.mean()
    print(f"Mean real gain {combined.real.mean():+.6f}, positive on {(combined.real > 0).sum()}/{len(combined)}.")
    print("Passes the submission gate." if passed else "Keep sub06.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="continue after seed 0 if real geometry wins the control")
    main(parser.parse_args().all)
