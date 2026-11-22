# SIFT matching part: geometric verification

Code: `sift_match.py` (packing, matcher, shortlist), `sift_tune.py` + `sift_tune_eval.py` (matcher tuning on a
sample), `sift_run.py` (full cache; `--qq` for query-to-query pairs), `sift_eval.py` (validation, now on V3) and
`sift_lnbnn.py` (one-vs-many LNBNN for hyena, added in the second round).

Outputs:
- `results/B_rsift_<split>.npz`, with split = `seed0..seed4` and `test`. The seed shortlists are built on
  `make_split(seed, **V2)`. V3 has the same gallery and a subset of the queries, so V3 is covered too. For `test`, the
  queries are test.csv and the gallery is all of train. Each file has one row per shortlist pair (query-major, cosine
  order within a query) with these arrays: `qid`, `gid` (U8 strings), `cos` (MiewID cosine, L2-normalised),
  `matches`, `matches_075`, `mutual`, `mutual_07`, `inliers`, `inliers_sim`, `nq` (query keypoints) and `ng` (gallery
  keypoints), all float32. Definitions are below.
- `results/B_rsift_qq_<split>.npz`: query-to-query pairs, same arrays. Here `gid` is the other query.
- `results/B_lnbnn_hyena_<split>.npz`: one-vs-many LNBNN identity scores for hyena: `qid`, `ident`, `score`.
- `results/B_rsift_eval.tsv` (V2), `results/B_rsift_eval_v3.tsv` (V3), `results/B_lnbnn_hyena_eval.txt` and
  `results/B_tune_*` (tuning sample).
- `results/B_packed/` (SIFT repacked as memory-mappable .npy) and `results/B_rsift_paircache.npz` (3.72M unique
  pairs plus a settings fingerprint). These are caches only. With them, a re-run of `sift_run.py` takes about 1 min.

## Method
Each image comes with up to 500 SIFT keypoints. Each keypoint has a position (x, y) in the crop and a 128-number
descriptor that summarises the gradient pattern of a small patch around it (4×4 cells × 8 orientation bins). If two
photos show the same flank of the same animal, the same spots or rosettes give similar descriptors, and they also sit
in the same spatial arrangement. We test both properties.

1. RootSIFT. L1-normalise each descriptor, then take the element-wise square root. The Euclidean distance between
   RootSIFT vectors equals the Hellinger distance between the original histograms, so a few large bins carry less
   weight. All descriptors are unit vectors, so distance² = 2 − 2·dot product, and one matrix product gives all
   500×500 distances of a pair.
2. Nearest neighbour with Lowe's ratio test (r = 0.8). For each keypoint of image A, find its nearest (d1) and
   second-nearest (d2) descriptor in B. Keep the match only if d1/d2 < 0.8. A distinctive match is much closer than
   any alternative. Repeated texture such as fur or grass has many near-equal candidates and is rejected. We match
   A→B and B→A and take the union, so the features are symmetric in the pair. That lets us compute each train-train
   pair once and reuse it across all seeds. Mutual matches pass the ratio test in both directions and are each
   other's nearest neighbour.
3. RANSAC geometric verification. Ratio-test matches still include many wrong ones. RANSAC repeatedly takes a minimal
   random sample (3 matches for an affine map), fits the transform and counts the matches that agree within 10 px.
   The largest agreeing set gives the inlier count. Wrong matches are scattered at random and rarely agree on one
   transform, while true matches on a roughly planar flank do. We use `cv2.estimateAffine2D` (6 dof), and cv2 is used
   only for this fit. With few matches an affine fit trivially "explains" 3 of them, so unrelated pairs score 2-4
   inliers and real evidence starts at about 10.
4. Images with 0 keypoints, and pairs with too few matches for the model, score 0. Nothing crashes and nothing
   downstream needs a special case.

Feature definitions (all at ratio 0.8 unless noted):
- `matches`: union of ratio matches (A→B ∪ B→A). `matches_075`: the same at 0.75.
- `mutual`: mutual ratio matches. `mutual_07`: the same at 0.7.
- `inliers`: affine RANSAC inliers (10 px) on `matches`.
- `inliers_sim`: inliers of similarity RANSAC (4 dof, `estimateAffinePartial2D`, 20 px).
- `nq`, `ng`: keypoint counts of the query and gallery image.
- Pairwise `lnbnn` (Σ over A's keypoints of d2 − d1) is directional and stays only in the pair cache.

## Shortlist rule
Per query, within its species, rank the gallery images by MiewID cosine (L2-normalised). The shortlist is the union of
(a) the top N = 100 images and (b) the top C = 3 images of each of the top M = 100 identities, where identities are
ranked by their best image (`sift_match.shortlist`). The mean size is about 310 images per query. No labels are used
except the gallery identities, which a code review confirmed.

| Shortlist recall (known val queries, 5 seeds) | V2 all | V2 hard (best cos < 0.8) | V3 all |
|---|---|---|---|
| hyena | 0.991 ± 0.003 | 0.990 | 0.991 |
| leopard | 0.985 ± 0.003 | 0.982 | 0.975 |

A plain top-N image list would need N ≈ 300 (hyena) or N > 500 (leopard) to reach 98%, because MiewID's misses are
spread over many identities. Capping the images per identity covers more identities for the same cost.

## Tuning (V1 split, seed0, 250 queries per species, 154k shortlist pairs; `results/B_tune_*_eval.txt`)
- A ratio of 0.8 is best as RANSAC input. At 0.9 there are many more outliers, RANSAC inliers get worse and matching
  is slower. With no ratio test, the raw NN counts are useless (AUC ≈ 0.49).
- The mutual count is consistently the best single feature (best pair AUC, best SIFT-only MAP) and needs no RANSAC.
- Affine (10 px) ≈ homography (20 px) > similarity. Homography was about 20× slower (12 ms per call at low inlier
  ratios), so we dropped it. Thresholds from 5 to 40 px barely matter for affine.
- RootSIFT is slightly better than raw SIFT (pair AUC +0.005 to +0.02, SIFT-only MAP +0.01 to +0.05). HotSpotter
  reported "no significant gain", which fits with a small difference.
- We dropped mirrored matching (permuting the descriptor bins and flipping x to match a flipped copy). On 60
  same-identity left-vs-right pairs per species, mirrored inliers were at noise level (median 3). Left and right
  flanks have different patterns and are not mirror images of each other.

## First results: V2 split (MAP@5 weighted with TEST_NEW_SHARE, mean ± std over 5 seeds)
The per-species NEW threshold (and the weight w) is tuned on the seed mean, as in `baseline.py`. Closed means known
queries only, with no NEW. Hard means known queries whose best MiewID image has cos < 0.8.

| species | method | t_new | MAP@5 | closed | closed hard |
|---|---|---|---|---|---|
| hyena | MiewID cos (baseline, V2-tuned) | 0.50 | 0.829 ± 0.007 | 0.834 | 0.819 |
| hyena | SIFT alone, `mutual` | 8 | 0.661 ± 0.016 | 0.635 | 0.604 |
| hyena | SIFT alone, `inliers` | 13 | 0.602 ± 0.017 | 0.551 | 0.527 |
| hyena | cos + 0.05·log1p(`inliers`) | 0.58 | **0.838 ± 0.004** | 0.844 | 0.829 |
| hyena | cos + 0.02·log1p(`mutual`) | 0.50 | 0.837 ± 0.006 | 0.845 | 0.831 |
| leopard | MiewID cos (baseline, V2-tuned) | 0.62 | 0.831 ± 0.021 | 0.839 | 0.820 |
| leopard | SIFT alone, `mutual` | 9 | 0.876 ± 0.011 | 0.854 | 0.827 |
| leopard | SIFT alone, `inliers` | 18 | 0.851 ± 0.016 | 0.828 | 0.800 |
| leopard | cos + 0.2·log1p(`inliers`) | 1.02 | 0.894 ± 0.016 | 0.888 | 0.867 |
| leopard | cos + 0.2·log1p(`mutual`) | 0.96 | **0.899 ± 0.011** | 0.892 | 0.869 |

`matches` and `inliers_sim` are clearly worse (full grid in `results/B_rsift_eval.tsv`). The blend is only a sanity
check. Calibrated fusion is done in the fusion part.

Same vs different identity, for query-gallery pairs inside the shortlist (seeds 0-1):

| | P(mutual ≥ 10 \| same) | P(mutual ≥ 10 \| diff) | P(inliers ≥ 20 \| same) | P(inliers ≥ 20 \| diff) |
|---|---|---|---|---|
| hyena | 0.115 | 0.0003 | 0.066 | 0.0003 |
| leopard | 0.132 | 0.0006 | 0.089 | 0.0004 |

Pair ROC-AUC is low: hyena 0.60 (inliers) / 0.63 (mutual), leopard 0.66 / 0.66, and about the same on pairs with
cos < 0.8. Most same-identity gallery images show another side or pose and get no matches. SIFT is a high-precision,
low-recall signal: when it fires (≥ 10 mutual), it is nearly always right. The fusion should therefore treat it as
strong evidence when it is large and as no information when it is small, not as a linear score.

NEW detection on V2 (ROC-AUC of known vs new query from the top identity score): for leopard, cos 0.840, SIFT alone
(mutual) 0.874, blend 0.897. For hyena, cos 0.875, SIFT alone 0.72, blend 0.875 (no gain).

## Second round: V3 split (V2 gallery, at most 12 hyena / 16 leopard queries per identity, MAP@5 weighted with NEW_SHARE_V3)

### Fixes after code review
- The pair cache is keyed by the unordered pair (a < b). `matches` and `mutual` are symmetric, and `inliers` is almost
  symmetric. Pairwise `lnbnn` and `nq`/`ng` are directional, though. In val about half the pairs are stored reversed,
  and in test none are. So `lnbnn` is no longer written to the split files, and `nq`/`ng` are turned back to
  (query, gallery) order on write. We checked this on 300 random rows per file.
- The cache stores a fingerprint of the matcher settings (`sift_run.FINGERPRINT`). A cache built with other settings
  is refused instead of being silently reused.
- `sift_eval.py` uses `make_split(seed, **V3)` + `NEW_SHARE_V3` and asserts that the cache covers every split query.

### V3 reference numbers (5 seeds; `results/B_rsift_eval_v3.tsv`, `results/B_lnbnn_hyena_eval.txt`)

| species | method | t_new | MAP@5 | closed |
|---|---|---|---|---|
| hyena | MiewID cos (baseline, V3-tuned) | 0.50 | 0.834 ± 0.006 | 0.832 |
| hyena | cos + 0.05·log1p(inliers) | 0.58 | 0.841 ± 0.003 | 0.841 |
| hyena | cos + 0.05·log1p(mutual) | 0.56 | 0.839 ± 0.007 | 0.849 |
| hyena | cos + 0.05·LNBNN (one-vs-many) | 0.50 | **0.845 ± 0.007** | 0.846 |
| hyena | cos + 0.05·log1p(inliers) + 0.05·LNBNN | 0.58 | 0.843 ± 0.006 | 0.848 |
| leopard | MiewID cos (baseline, V3-tuned) | 0.52 | 0.797 ± 0.016 | 0.795 |
| leopard | cos + 0.15·log1p(inliers) | 0.84 | 0.837 ± 0.016 | 0.839 |
| leopard | cos + 0.1·log1p(mutual) | 0.68 | **0.840 ± 0.014** | 0.843 |

The leopard gain shrinks from +6.8 points on V2 to +4.3 on V3, so part of the V2 gain came from big identities with
many queries. NEW-detection AUC on V3: leopard cos 0.851, blend (mutual) 0.881. Hyena 0.871 and 0.867, so no gain.

### Query-to-query pairs (`sift_run.py --qq`)
Each query is matched against its top 50 other same-species queries by MiewID cosine. No labels are used. The splits
are seed0..4 with `make_split(seed, **V3)` (78-82k pairs each) and test-to-test (139,550 pairs). Most val pairs were
already in the cache, and the 141k new pairs took 60 s. As a sanity check on seeds 0-1, a pair with `mutual` ≥ 10 is
the same individual 88-89% of the time for hyena and 93-94% for leopard. These pairs are 1-2% of the shortlist. On
test, 2.4% of query-to-query pairs reach `mutual` ≥ 10.

### Hyena: one-vs-many LNBNN (`sift_lnbnn.py`, about 20 min in total)
This is HotSpotter-style scoring. We stack all descriptors of the query's shortlist images (about 310 images, 150k
descriptors). For each query keypoint we take its nearest database descriptor and the nearest one from a different
identity (searched in the top 8). The keypoint votes (d_other − d_nn) for its nearest neighbour's identity, and the
identity score is the sum of the votes. It uses every keypoint, not just the ratio-test survivors, and needs no
geometry, so it suits hyenas, where few pairs pass RANSAC. It is directional by design: the query keypoints vote, and
the query is the voter in val and test alike.

Hyena goes from the V3-tuned baseline 0.834 to 0.845 (+1.1 points; the pairwise blend gives +0.7). That is within about 1.5 std, so the gain
is small. Adding LNBNN on top of the pairwise blend gives nothing more. It costs 0.75 s per query, about 95 s per seed
and 185 s for test (8 workers). We did not try ratio 0.85-0.9 or lower RANSAC thresholds in the time we had. The
earlier tuning already showed these as flat or worse for hyena.

Caveats: LNBNN scores depend on the gallery. A bigger test gallery means more competing identities and somewhat lower
scores, so the weight tuned on val may not transfer exactly. We did not compute leopard LNBNN (it would take about
12 min).

## Timing (12-core laptop shared with other jobs, 8 workers)
- One pair costs about 4-5 ms CPU: one 500×500 matrix product, NN and second NN in both directions, and 2 RANSAC
  fits.
- The full query-gallery cache has 3.58M unique pairs (5 seeds + test; 0.8-1.0M shortlist pairs per split, 0.90M for
  test) and took 32 min. Query-to-query pairs took 1 min and hyena LNBNN 8 min. Writing the split files takes about
  1 min.

## Surprises and caveats
- Leopards gain a lot and hyenas little. Hyena SIFT alone is poor.
- Pairs with zero keypoints are 3.5% of hyena shortlist pairs and 0.9% of leopard pairs.
- Blend weights are large for leopard. NEW thresholds go above 1 because blend scores are no longer cosines. A
  per-species calibration in the fusion part handles this.
