# Fusion part: score fusion, the new_individual decision and test-to-test features

Code: `fusion.py` (features, models, ranking, validation) and `fusion_prior.py` (prior shift, test submission).
Logs: `results/D_log_*.txt`. No extra packages are installed; sklearn's HistGradientBoosting is the GBM.

```
python src/fusion.py [sources]          # val table           -> results/D_val_<tag>.pkl, D_log_val_*.txt
python src/fusion_prior.py [sources]    # prior shift + test  -> submissions/D_fusion_<tag>.csv
python src/fusion.py --shift [sources]  # gallery-size shift check
python -c "import fusion; fusion.cap_stats()"   # query-density matching (QUERY_CAP)
sources: miewid | npz:<prefix> (image-level, e.g. npz:A_best) | pairs:<prefix>:<key> (SIFT shortlist)
```

Names used below: "A" is the image-level score file from the global descriptor part (`A_best`, WCCN-whitened MiewID
in the final version). "B" is the SIFT pair counts from the SIFT matching part (`B_rsift`). "tt" means the
test-to-test features. Model tags: `D_fusion_npz-A_best_miewid` was submitted as sub02 (v2), and D2 (A + B + tt) was
submitted as sub03 (v3).

## 1. What each step does

### Candidates and features
For each query we take the 15 most similar train identities by the first score source. For each (query, identity)
pair we describe the evidence:
- the best score to any image of that identity, the mean of its best two images, and the mean over all its images;
- how far below the query's best identity it is, and its rank;
- how many gallery images the identity has;
- viewpoint compatibility: +1 same viewpoint, −1 opposite flank (left vs right), 0 otherwise, for the best-matching
  image and as a mean over the identity.

Every score source (MiewID cosine, A, B) adds its own max, top-2, mean and gap columns. The query-level features are
the top-1 score, the top-2 score and their margin.

### Test-to-test features (label-free)
The queries are looked at together, without their labels, using MiewID cosine.
- `qq1` is the cosine to the closest other query, and `qq_minus_top` is how much closer that is than the best train
  image. A query whose nearest neighbour is another test image, much closer than any train image, is probably a new
  animal that appears several times in test.
- `n_closer` counts the other queries that are closer than the best train image.
- The two-hop score is `th(q, j) = max over other queries q' of min(cos(q, q'), score(q', j))`. In words: q looks like
  q', and q' looks like identity j. This is soft pseudo-labelling. It has the effect of adding confident test images to
  the gallery, but as a feature whose weight the model learns.
- Clustering: average-linkage agglomerative clustering of the queries at cosine 0.6. Features are the cluster size,
  whether another member has a better train match, and a cluster vote (the mean score of the other members for
  identity j).
- SIFT between queries (`qq:B_rsift_qq:mutual`, added in the second round): `qqs1` is the most mutual SIFT matches to
  another query, `qqs_fire` is how many queries have ≥ 10 mutual matches with it, and `ths(q, j)` is the best MiewID
  score for identity j among the queries that SIFT says are the same animal.
- We tried and removed an explicit round-2 pseudo-labelling pass, which used the round-1 probabilities of the other
  queries as features. It gave +0.002 to +0.003, within noise. A code review also found that its round-2 training used
  in-sample round-1 predictions (optimistic stacking), so it was deleted.

### Two classifiers
- The pair model gives P(query has identity j | pair features). It is trained on (query, candidate) rows with target
  "same identity". All queries are used, so for a new query all its rows are negatives.
- The query model gives P(query is new | query features), with target "label is new_individual".

The main model is logistic regression on standardised features. Histogram gradient boosting is the comparison.

### Ranking by expected gain (where NEW goes)
MAP@5 gives 1/k if the right label is at rank k, so the expected score of a list is Σ_k P(item k is right)/k. This is
largest when the items are sorted by P(right). So we put the 15 candidate probabilities and P(new) in one list, sort it
and keep 5. NEW lands at rank 1 when it is the most likely outcome and lower otherwise. There is no hand-set
threshold. Rule `raw` uses p_j directly, because the pair model already includes the chance of "new". Rule `gain`
renormalises: P(j) = (1 − P(new))·p_j/Σp. `raw` is slightly better.

### Prior shift
The models are trained where about 40% of queries are new (π0). If the real share π differs, Bayes' rule says the odds
new : identity must be multiplied by [π/(1−π)] / [π0/(1−π0)]. We do that at ranking time. We estimate π from the
unlabelled test posteriors with the EM algorithm of Saerens et al. (2002): guess π, correct the P(new) of every test
image to π, set π to their mean, and repeat until it converges. As a cross-check we fit a two-component mixture on the
top-1 score, with class densities from a KDE of the new and known val queries and the mixing weight fitted by EM.

## 2. Validation protocol (why there is no leakage)

- Splits: `make_split(seed, **V2)` (encounter-aware), seeds 0-4, per species. MAP@5 is weighted to `TEST_NEW_SHARE`
  (hyena 0.30, leopard 0.50), mean ± std over seeds. Every method, including the baseline threshold, is tuned or
  prior-corrected for that same share.
- Cross-fitting. Within each split, the queries are cut into 5 folds by identity (`GroupKFold`), so all images of a
  new animal fall in one fold. Models are trained on 4 folds and predict the 5th. Every query is therefore scored by a
  model that never saw its label, or any image of its identity, as a training query. Features use only gallery labels
  and unlabelled query-to-query similarity (MiewID cosine and the SIFT counts).
- From the SIFT files we use only the symmetric pair features (`mutual`, `inliers`). `lnbnn`, `nq` and `ng` are
  directional and are stored in mixed direction in the SIFT cache, as a code review pointed out. Pairs outside the
  SIFT shortlist count as 0, and the loader asserts that every query is in the file.
- Model choices (LR vs GBM, raw vs gain, with or without test-to-test) are picked on the mean over seeds. This is the
  same mild selection as for the baseline threshold, which is tuned on the same splits.
- Test. The models are trained on all 5 val splits pooled (train images only) and applied to test, with all of train
  as the gallery. No test label exists or is used. Test images are used only without labels: test-to-test features,
  the EM prior estimate and the query-density cap below.
- Query-density cap. In val, a held-out identity brings all of its images into the queries (for a leopard, up to
  hundreds). So val queries repeat each other far more than test queries do: the leopard mean nearest-other-query
  cosine is 0.70 in val and 0.61 in test. This shifted the test-to-test features. On test, the leopard model's EM new
  share was 0.21 with those features and 0.43 without. The fix keeps at most 12 (hyena) / 16 (leopard) random queries
  per identity in val (`QUERY_CAP`). We chose the caps so that the unlabelled statistics of the val queries (mean qq1,
  qq_minus_top, n_closer) match the test queries (`cap_stats()`). All final numbers use the capped val.
- Gallery-size shift. Test uses the full train gallery, but the model was trained with about 60% of it as gallery.
  `--shift` mimics this on val by thinning the gallery to 60% for the training folds: hyena 0.845 vs 0.847, leopard
  0.866 vs 0.870 (uncapped V2). The cost is small and needs no correction.
- Prior experiment. Cross-fitted predictions are re-scored on random subsets with a chosen new share (10 repeats per
  seed). The KDE reference for a seed uses the other seeds only.

## 3. First round: V2, capped queries, MiewID and the interim A

Val MAP@5 on V2 with capped queries, weighted hyena 0.30 / leopard 0.50, mean ± std over 5 seeds. In this round A_best
was still the interim PCA-whitened version from the global descriptor part.

| Method | hyena | leopard |
|---|---|---|
| Baseline: MiewID cosine, V2-tuned constant threshold (t=0.50 / 0.54) | 0.828 ± 0.006 | 0.830 ± 0.015 |
| LR fusion, MiewID only, no test↔test | 0.843 ± 0.004 | 0.848 ± 0.013 |
| LR fusion, MiewID + test↔test, raw (**D_fusion_miewid**) | **0.848 ± 0.004** | **0.850 ± 0.012** |
| same, `gain` rule | 0.846 ± 0.005 | 0.849 ± 0.014 |
| same, GBM instead of LR | 0.848 ± 0.006 | 0.844 ± 0.012 |
| A_best alone, constant threshold (t≈0.20 / 0.31) | 0.852 | 0.845 |
| LR fusion, A_best + MiewID, no test↔test | 0.867 ± 0.008 | 0.857 ± 0.012 |
| LR fusion, A_best + MiewID + test↔test, raw (**D_fusion_npz-A_best_miewid**) | **0.879 ± 0.008** | **0.857 ± 0.011** |
| same, GBM | 0.872 ± 0.010 | 0.854 ± 0.011 |

Earlier runs, for the record. On uncapped V2 with MiewID: baseline (V2-tuned) 0.829 / 0.831, LR+tt 0.847 / 0.870, and with
round-2 pseudo-labels 0.848 / 0.873 (within noise, not used). The leopard test-to-test gain on uncapped val (+0.015)
shrinks to +0.002 after capping, so it was mostly a val artefact. On the V1 split (unweighted): baseline
(sub01 as submitted, thresholds 0.52 / 0.62) 0.862 / 0.864, LR+tt 0.886 / 0.903, inflated by near-duplicates.

Sensitivity to the true new share (`results/D_prior_sensitivity_*.csv`, A+MiewID, weighted MAP@5):

| true share | hyena baseline (t tuned at val share) | hyena fusion, assumed = true | hyena fusion, assumed off by ±0.1 | leopard baseline | leopard fusion, assumed = true | leopard fusion, off by ±0.1 |
|---|---|---|---|---|---|---|
| 0.2 | 0.839 | 0.871 | 0.865–0.869 | 0.787 | 0.805 | 0.798–0.803 |
| 0.3 | 0.852 | 0.879 | 0.877 | 0.805 | 0.820 | 0.817–0.818 |
| 0.5 | 0.877 | 0.898 | 0.897–0.902 | 0.843 | 0.857 | 0.855–0.858 |

Fusion beats the baseline at every share, and misjudging the share by ±0.1 costs ≤ 0.006. The baseline's best
threshold moves with the share (hyena 0.17 to 0.24 on A's scale, from 10% to 60% new).

## 4. Second round: V3, final A (WCCN) and B

V3 split, MAP@5 weighted to NEW_SHARE_V3 (0.33 / 0.33). LR, raw rule, prior-corrected to 0.33, mean ± std over 5
seeds. B = SIFT `mutual` + `inliers` (log1p; per-identity max, top-2, mean and gap; number of images with ≥ 10;
number of identities firing per query).

| Sources (pair features) | no tt hyena | no tt leopard | +tt hyena | +tt leopard |
|---|---|---|---|---|
| Baseline MiewID cosine, V3-tuned constant threshold | 0.834 ± 0.006 | 0.797 ± 0.016 | | |
| Baseline A_best, constant threshold | 0.864 ± 0.007 | 0.821 ± 0.017 | | |
| Blend MiewID + w·log1p(mutual), constant threshold (SIFT part's rule, w tuned) | 0.839 ± 0.007 | 0.840 ± 0.014 | | |
| Blend A_best + w·log1p(mutual), constant threshold | 0.868 ± 0.007 | 0.850 ± 0.011 | | |
| A | 0.872 ± 0.007 | 0.830 ± 0.014 | 0.882 ± 0.007 | 0.833 ± 0.015 |
| A + MiewID | 0.871 ± 0.005 | 0.832 ± 0.015 | 0.881 ± 0.008 | 0.833 ± 0.015 |
| MiewID + B | 0.855 ± 0.004 | 0.850 ± 0.011 | 0.860 ± 0.010 | 0.850 ± 0.013 |
| **A + B** (**D2_npz-A_best_pairs-B_rsift-mutual_pairs-B_rsift-inliers**) | 0.876 ± 0.008 | 0.857 ± 0.011 | **0.886 ± 0.010** | **0.860 ± 0.013** |
| A + MiewID + B | 0.875 ± 0.006 | 0.859 ± 0.010 | 0.885 ± 0.011 | 0.859 ± 0.014 |
| A + MiewID + B + query↔query SIFT (D2_…_qq-…) | | | 0.885 ± 0.012 | 0.860 ± 0.012 |
| same, GBM | | | 0.882 ± 0.006 | 0.858 ± 0.011 |

What each part adds on top of the rest: A over MiewID +0.02 hyena / +0.01 leopard; B +0.004 hyena / +0.027 leopard;
test-to-test +0.010 hyena / +0.000 to +0.003 leopard. Raw MiewID next to A, and query-to-query SIFT, add 0. The fused
LR beats the simple SIFT blend by +0.018 hyena / +0.010 leopard, so it is not under-using SIFT.

Test new share: EM hyena 0.40 (full model) / 0.38 (A+B model), leopard 0.335 / 0.325; KDE mixture 0.38 / 0.32. With
the final A, the hyena estimate moved up from 0.34-0.36 to about 0.39. Sensitivity (`results/D_prior_sensitivity_*.csv`):
assuming a share that is 0.1 off costs ≤ 0.005, so NEW_SHARE_V3 = 0.33 is fine for evaluation. The submission uses
the per-species EM estimate. On test the full model puts NEW first for 45% of images in both species.

## 5. Extra features after the error analysis: viewpoint coverage, K = 30, prototype

V3, NEW_SHARE_V3, LR + test-to-test, raw rule. New CLI tokens: `vp` (viewpoint-coverage features), `K=30`
(candidates per query) and the source `proto` (cosine to each identity's mean WCCN embedding, with A's transform
refitted on the gallery only). Tags start with `D3_`.

- Viewpoint coverage (`vp_features`). A gallery image covers the query if it shows the same flank (left or right), or,
  for queries with no flank, the same exact viewpoint. Pair features: whether the candidate has a covering image, how
  many, the best A score among covering vs other images, and best score × "not covered". Query features: side one-hot,
  exact flank, the fraction of the top-K candidates that are covered, the best covered score, and top-1 × "no flank".
- Prototype. The query is compared with the identity mean in WCCN space. This is robust when one gallery image is an
  odd photo.

| Cell | hyena | leopard | paired diff vs D2 (hyena / leopard) |
|---|---|---|---|
| D2 (A + B, K15) | 0.886 ± 0.010 | 0.860 ± 0.013 | |
| + vp | 0.884 ± 0.009 | 0.857 ± 0.013 | −0.002 ± 0.002 / −0.003 ± 0.002 |
| + vp + K30 | 0.885 ± 0.009 | 0.861 ± 0.013 | −0.000 / +0.001 |
| + vp + K30 + proto | 0.888 ± 0.008 | 0.861 ± 0.013 | +0.003 ± 0.004 / +0.002 ± 0.002 |
| + proto (K15, no vp) | 0.886 ± 0.010 | 0.860 ± 0.013 | |
| **+ proto + K30 (no vp)** (D3 file, not submitted) | **0.887 ± 0.010** | **0.862 ± 0.014** | +0.002 ± 0.005 / +0.002 ± 0.001 (leopard 5/5 seeds up) |

GBM on the same features was never better. It should be able to use coverage × score interactions, but it does not.

Error analysis (`python src/error_analysis.py <tag>`, `results/D3_log_error_analysis_*.txt`): K = 30 moves known truths
from "not in candidates" (hyena 0.022 to 0.011, leopard 0.053 to 0.040 MAP loss) into "in candidates, not top 5",
because the model still ranks them low. The net gain is small. The viewpoint features did not shrink the largest
bucket, "known, NEW ranked above the truth" (about 35%). A known animal with no same-flank gallery image looks the
same as a new animal to every feature, and pushing NEW down for uncovered queries costs as much on new queries as it
gains on known ones. The remaining losses are mostly out of reach for score features, and the gains in this round are
within noise. The D3 file was written but not submitted, and D2 (sub03) stays the final model.

## 6. New-share estimate for the real test set

We checked the estimators on val by subsampling to a known share (10 repeats × 5 seeds). EM is unbiased (for example,
true 0.30 gives 0.30 ± 0.01 for both species). The KDE mixture is also unbiased but noisier (± 0.03-0.05).

| test estimate | hyena | leopard |
|---|---|---|
| EM on P(new), MiewID model | 0.36 | 0.33 |
| EM on P(new), A+MiewID model | 0.34 | 0.33 |
| KDE mixture on top-1 MiewID cosine | 0.30 | 0.33 |
| KDE mixture on top-1 A score | 0.27 | 0.27 |
| uncapped val reference (for comparison, shifted) | EM 0.31, KDE 0.30 | EM 0.21 (tt-shifted), KDE 0.53 |

Our estimate from these first-round models was hyena ≈ 0.33 (range 0.27-0.36) and leopard ≈ 0.33 (range 0.27-0.33).
An earlier leopard estimate of 0.50 came from an uncapped reference. Its known queries are dominated by big
identities with high top-1 scores, which pushes the mixture weight toward new. The submissions are prior-corrected to
the EM estimate per species. On test the A+MiewID model puts NEW first for 40% (hyena) / 47% (leopard) of images, and
NEW is in the top 5 for about 99%.

## 7. Adding score sources

- Global descriptor scores (image-level, PLAN.md format `results/<prefix>_<split>.npz`, keys `<species>_S/_qid/_gid`):
  add `npz:<prefix>`. The files must exist for `seed0..seed4` (V2 or V3 split; V3 queries are a subset) and `test`.
- SIFT pair counts (pair-level `results/<prefix>_<split>.npz` with `qid`, `gid` and count arrays): add
  `pairs:<prefix>:<key>` once per symmetric count feature (`mutual`, `inliers`). Pairs outside the shortlist get 0.
  Query-to-query pairs: `qq:<prefix>:<key>`.
- The first source defines the candidates, so put the strongest first. The final model (sub03) is:
  `python src/fusion.py npz:A_best pairs:B_rsift:mutual pairs:B_rsift:inliers && python src/fusion_prior.py <same>`
  → `submissions/D2_npz-A_best_pairs-B_rsift-mutual_pairs-B_rsift-inliers.csv`. `fusion.py --ablate "<src list>" ...`
  runs several source lists, and `--blend <src>` scores the simple SIFT blend. Don't run it while the global descriptor
  or SIFT scripts are rewriting their output files.
