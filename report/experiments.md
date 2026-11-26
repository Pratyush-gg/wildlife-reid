# Everything we tried

A single list of what we found in the data and every experiment we ran, with its result and whether we kept it. The numbers come from `WORKLOG.md` (outside the repo), `notes/` and `report/draft.md`.

Unless stated otherwise, scores are validation MAP@5 on the V3 split, hyena / leopard, mean over 5 seeds, weighted so that new animals are 33% of the score. A change counts as real only if it is better on at least 4 of the 5 seeds.

## Submissions

| Tag | Version | What changed | Validation | Public score |
|---|---|---|---|---|
| sub01 | v1 | MiewID cosine, one threshold per species for `new_individual` | 0.827 / 0.764 | 0.74315 |
| sub02 | v2 | PCA-whitened MiewID, logistic regression fusion, test-to-test features | 0.882 / 0.826 | 0.81146 |
| sub03 | v3 | WCCN whitening and SIFT match counts in the fusion | 0.886 / 0.860 | 0.84140 |
| sub04 | probe | every image `new_individual`, to measure the share of new animals | | 0.31113 |
| sub05 | v4 | per-animal classifier, prototypes, 30 candidates, the measured new share | 0.890 / 0.866 | 0.85468 |
| sub06 | v5 | SIFT on 20 photos of each of the top 30 leopard candidates | 0.890 / 0.870 | 0.85504 |
| sub06b | v6 | round-2 query-neighbour features, nested cross-fitting (Ayan) | 0.893 / 0.871 | 0.85623 |
| sub07 | v7 | encounter k-reciprocal, SIFT inlier spread, out-of-fold round 2, average of logistic regression and gradient boosting | 0.898 / 0.876 | 0.86955 |
| sub08 | v8, final | v7 plus whole-gallery LNBNN for leopards: up to 10 extra candidate animals and the LNBNN score as a feature | 0.898 / 0.878 | 0.87154 |

## What the data told us

| Finding | Evidence | What we did with it |
|---|---|---|
| Leopards are very unbalanced | 99 leopards have 1 photo, one has 391. Hyenas: median 6 photos per animal | Per-animal features (max, top 2, mean, number of photos) in the fusion |
| Photos come in bursts of near-copies | With a random split, 36% of known leopard queries had a near-copy in the gallery (cosine > 0.8), against 18% in test | Validation keeps each "encounter" (photos linked by cosine > 0.85) on one side (split V2) |
| Validation queries repeated each other more than test images do | Nearest other leopard query: cosine 0.70 in validation, 0.61 in test | At most 12 hyena / 16 leopard queries per animal (split V3) |
| About 31% of public test images are new animals | sub04 probe scored 0.31113 | Scaled the model's new-share estimate to match (sub05). It changed under 1% of first guesses |
| Known test animals are harder to match than known validation animals | The model's own estimate of the new share was 0.349, but the probe says 0.311. Typical best-match score of known hyenas: 0.385 on test vs 0.412 in validation | Explains much of the gap between validation (~0.88) and the public score (~0.855) |
| Flank coverage is the main limit | For 6% of known queries the gallery has no photo of that animal's flank. They cause 37–48% of the "true animal not among the candidates" losses. Front/back leopard views are 31% of known leopards but about half of the leopard misses | No feature can fix this. A known animal seen from an unseen side looks new |
| SIFT works for leopards, not for hyenas | SIFT fires (10+ matches) on the true animal for 70% of known leopards but only 42% of known hyenas. SIFT alone: leopard 0.876, hyena 0.661 (V2) | SIFT is the main leopard evidence. Hyena SIFT work gave nothing |
| No leak in the file order | Neighbouring test ids are no more similar than random pairs (cosine 0.163 vs 0.152). The CSV has only species and viewpoint | Nothing to use |

Where validation loses points with sub03 (share of the MAP@5 lost, hyena / leopard): known animal ranked below `new_individual` 35% / 32%, true animal not among the 15 candidates 19% / 38%, among the candidates but not in the top 5 20% / 15%, new animal but `new_individual` ranked 2nd to 5th 15% / 11%, wrong animal first 9% / 5%.

## Experiments

### MiewID whitening (Ayan)

| Idea | Result | Kept? |
|---|---|---|
| Signed square root, centring | V2: 0.831 / 0.851 vs plain cosine 0.830 / 0.831 | Yes, as the first step |
| PCA whitening (1,024 dimensions) | V2: 0.850 / 0.853 | Used in sub02 |
| LDA with shrinkage | V2: 0.851 / 0.865 | No, WCCN is better |
| WCCN (whitening by the variation within each animal) | V2: 0.858 / 0.871. V3: 0.864 / 0.820 vs plain cosine 0.834 / 0.797 | Yes, from sub03 |
| Penalty or exclusion for the opposite flank | Flat | No. MiewID already scores opposite flanks low |
| Query expansion, database-side augmentation | Flat | No |
| k-reciprocal re-ranking | Hyena +0.009, leopard −0.011 | No. It overlaps with the test-to-test features |
| Mean vector per animal instead of the best photo | Leopard 0.698 | No. Big leopard identities have very different photos |

### SIFT matching (Tejas)

| Idea | Result | Kept? |
|---|---|---|
| RootSIFT, ratio test 0.8 both ways, affine RANSAC at 10 px | Leopard +0.027, hyena +0.004 in the fusion | Yes, from sub03 |
| Ratio 0.9, other RANSAC tolerances | Flat or worse | No |
| Homography instead of affine | About equal, 20 times slower | No |
| Mirrored SIFT (to match left with right) | Noise (median 3 inliers) | No. Left and right flanks are different patterns |
| Hyena one-vs-many voting (LNBNN) | +0.011 alone, nothing on top of the fusion | No |
| Test-to-test SIFT | +0.000 | No |
| Leopards: 20 more photos of each of the top 30 candidates | Leopard +0.004 on all 5 seeds. New pairs rarely fire (0.09%, and only 30% of those are the right animal), but the misses are evidence against a candidate | Yes, sub06 |
| Hyenas: all photos of the top 30 candidates | Hyena +0.001, better on only 2 of 5 seeds | No. Hyena SIFT fails on the right photos themselves |
| Unused SIFT counts (ratio 0.7 and 0.75, similarity RANSAC) as extra features | −0.000 / −0.000, mixed seeds | No. Same information as the counts we use |
| Use a few mutual SIFT matches to predict where extra matching spots should be, then promote a known animal above NEW | Hyena −0.00126, leopard +0.00043. Real coordinates recovered more matches than shuffled coordinates. Of 81 promotions, 28 improved the true rank and 43 made it worse | Dropped. Combined MAP@5 fell from 0.87882 to 0.87851 |

### Fusion and `new_individual` (Ayan, Pratyush)

| Idea | Result | Kept? |
|---|---|---|
| Logistic regression on pair and query features, cross-fitted, ranking known animals and `new_individual` by probability | Beats a tuned threshold by +0.018 / +0.010 | Yes, from sub02 |
| Test-to-test features (nearest other test image, two-hop links, clusters) | +0.010 / +0.002 | Yes, from sub02 |
| EM estimate of the new share in test | Unbiased on validation (true 0.30 gives 0.30 ± 0.01) | Yes |
| `gain` rule: P(animal) = (1 − P(new)) × P(animal given known) | 0.888 / 0.865 vs 0.890 / 0.866 | No |
| Gradient boosting instead of logistic regression | Always slightly worse | No |
| Average of logistic regression and gradient boosting | +0.001 / +0.002 (hyena 2/5 seeds, leopard 4/5) | No, too small to submit |
| Viewpoint coverage features | −0.002 / −0.003 | No |
| 30 candidates instead of 15 | About +0.001 on its own | Yes, with the prototypes (sub05) |
| Prototype score (cosine to each animal's mean WCCN vector) | About +0.002 / +0.002 | Yes (sub05) |
| Per-animal logistic regression classifier (Ayan) | Alone +0.003. Together with prototypes and 30 candidates +0.004 / +0.007, and +0.013 on Kaggle | Yes, sub05 |
| Same classifier as LinearSVC | +0.004 / +0.001 | No, logistic regression is better |
| Three more classifiers (PCA-whitened, raw, kernel features) | −0.001 / −0.004 | No. They repeat the first one |
| Round 2: features from what round 1 believes about the other test images | +0.002 / −0.002 | No |
| Learned pair model (gradient boosting on two WCCN vectors) | Alone weaker than WCCN cosine, as an extra score −0.000 / −0.001 | No |
| Agreement features: does each score pick the same top animal as WCCN, and how far below its own best is it at the WCCN winner | −0.004 / +0.001 (hyena worse on 5/5 seeds) | No. The per-candidate scores already carry this; extra columns add noise |
| Cross-flank WCCN: whitening fitted only on left-minus-right differences of the same animal, as an extra score | Alone it helps the target cases a little (known hyenas with no same-flank photo: true animal in top 5 for 53% vs 32%). In the fusion: +0.000 / −0.002 (leopard worse on 5/5) | No. Only about 8% of known queries lack their flank, too few to outweigh the noise |
| Classifier on (animal, flank) sub-classes, best sub-class per animal | Added: +0.002 / −0.002. Replacing the current classifier: +0.000 / −0.003 | No. Many leopards have 1–3 photos, so flank sub-classes get too few examples |
| Same-flank WCCN (variation measured inside (animal, flank) groups) | −0.001 / −0.000 | No |
| RBF kernel ridge regression to class-balanced labels | −0.001 / −0.001 (hyena worse on 5/5) | No |
| k-reciprocal re-ranking against one mean vector per gallery encounter | +0.003 / −0.000 (hyena 4/5), weighted +0.001 | No. Deduplicating fixed the leopard drop of plain k-reciprocal, but the gain inside the fusion is small |
| WCCN with each encounter weighted equally | +0.000 / −0.001 | No |
| Classifier with tau-normalised weights (w / \|w\|^0.5) | Added: +0.000 / −0.001. Replacing: −0.002 / −0.002 | No |
| Image quality: raw MiewID vector length as a feature | −0.001 / −0.002 (0/5 weighted) | No. It hints at whether the top match is right (AUC 0.66 / 0.59) but not at known vs new (0.53 / 0.50). Crop size and keypoint count carry nothing |
| **Full stack**: encounter k-reciprocal + SIFT inlier spread (Ayan's idea, borderline pairs) + round 2 (fully out-of-fold) + average of logistic regression and gradient boosting | **+0.008 / +0.006, overall +0.0067, better on 5/5 seeds**. Each part alone was +0.001 to +0.003. Gradient boosting uses the round-2 features in ways logistic regression can't | Yes, sub07 |
| Rejected features added back into the sub07 stack, one at a time (flank classifier, same-flank WCCN, encounter-balanced WCCN, tau classifier, cross-flank WCCN, agreement features, image quality) and all together | Every one lower than sub07: overall −0.001 to −0.002, better on 0 or 1 of 5 seeds. All together −0.002 (2/5) | No. Gradient boosting doesn't rescue them. They add noise, not information |
| Fusion model changes on top of sub07 (Gemini): LightGBM, CatBoost, residual trees started from the LR log-odds, monotonic constraints, 3- to 7-model blends, log-odds averaging, other weights, the factorised "gain" ranking, round-1 beliefs from LR+GBM, round 3, within-query z-scores and margins, noisy-OR neighbour features. 6 feature variants × 20 blends | Best: relative features with LR+GBM+LightGBM, +0.001 / +0.001, overall +0.0010 (3/5). Most were lower. Single LightGBM, CatBoost and residual models were −0.003 to −0.006. The gain ranking was −0.003 | No. sub07's simple LR+GBM average is already as good as any of these |
| New sources inside sub07 (Gemini): hard-negative XQDA on MiewID; centre-weighted RootSIFT VLAD; spatial-first SIFT (mutual matches with no ratio test, kept when nearby keypoints agree) on the top 10 animals × 5 photos, plus the union over an animal's photos | XQDA +0.001 / −0.001, overall −0.0003. VLAD −0.0008. Spatial SIFT −0.0009, with union −0.0010, replacing spread −0.0015. All three −0.0012 | No. Alone, XQDA finds the right hyena first for 74% of queries (WCCN: 85%) and VLAD for 26%. Neither adds to what the stack already knows |
| Known-vs-new decision (Gemini): P(new) recalibrated as sigmoid(a·logit + b), chosen on 4 seeds and scored on the 5th; a "c_k vs NEW" classifier trained only on queries whose answer is c_k or NEW, weighted by the MAP@5 value of each swap; a rank-1-only version; both with Gumbel tail scores, LOF and tight-clique features | Recalibration −0.0016 (0/5). c_k vs NEW −0.0037, with extra features −0.0024. Rank-1 only −0.0031 | No. sub07's P(new) is already calibrated where it matters |
| Gemini round 6, inside sub07: whole-gallery HotSpotter LNBNN (faiss over every gallery RootSIFT descriptor); top-3 matching with local Hough voting and MAGSAC; NCA; SupCon metric learning in numpy (linear map started at WCCN, and a residual MLP); label propagation over a WCCN or WCCN+SIFT query graph; bagged GBM | Bagged GBM −0.0003 (3/5). SupCon linear −0.0008, NCA −0.0010, SupCon MLP −0.0010, LNBNN −0.0013, Hough+MAGSAC −0.0014, label propagation −0.0029 (SIFT graph) and −0.0035 (WCCN graph), everything −0.0032 | No. Alone, the right animal comes first: WCCN 84% / 79%, SupCon linear 84% / 79%, LNBNN 51% / 74%, NCA 70% / 66%. SupCon gets worse the longer it trains on the gallery |
| LNBNN adds candidates: WCCN top 30 plus up to 10 LNBNN animals outside it (new `fusion.CAND` hook) | Leopards' true animal among the candidates: 94.0% → 95.1% (animal sum) and 95.6% (best photo). Leopard MAP@5 +0.0019 and +0.0017, better on 5/5 seeds both times. Hyena −0.0013 / −0.0025 (its WCCN recall is already 98.4%). A plain WCCN top 40: −0.0009 / −0.0000. Using it for leopards only would give +0.0011 overall (5/5) | Yes, for leopards only: sub08 (public 0.87154, +0.0020). A real but small gain: most rescued animals still don't make the top of the ranking |
| XGBoost in the sub07 stack (depth 3, min child weight 20, subsample 0.7, columns 0.6, λ 15, 300 trees), alone, residual from the LR log-odds, and blended | Alone −0.0069, residual −0.0050, with LR −0.0027, with LR+GBM −0.0014. All 0/5 | No. Worse than sklearn's gradient boosting, like LightGBM and CatBoost |
| Discount a gallery photo's WCCN score when it also closely matches five other animals | Hyena +0.00106, leopard −0.00064. Combined +0.00010 on average, positive on 2/5 seeds | Dropped. Gained 24 correct first guesses and lost 23 |
| Learn a score for each RootSIFT match from verified same-animal pairs and lookalikes | Two-seed pilot on 27,295 photo-pair appearances. Mean combined change was −0.00028 against sub06 and +0.00002 against ordinary counts on the same pairs | Dropped after both seeds scored below sub06 |

### Where sub07 loses points

Validation, mean over 5 seeds. Each number is that cause's share of the weighted MAP@5 loss.

| Cause | Hyena | Leopard |
|---|---|---|
| Known animal, but `new_individual` ranked above it | 72% | 54% |
| Known animal not among the 30 candidates | 10% | 33% |
| New animal, `new_individual` not first | 14% | 11% |
| Known animal, other animals ranked above it | 3% | 2% |

If NEW were always placed perfectly and the animal order kept, the score would rise by 0.040 for both species. Most of that (0.020 / 0.022) comes from queries where the true animal sits second, right behind NEW. But in that zone sub07's P(new) is already well calibrated. Where P(new) and P(c1) are within 0.05 of each other, about half the queries are truly new and half are c1. These cases are genuinely ambiguous, so the ceiling can't be reached.

The confident errors (`experiments/tail_check.py`) are the queries where P(new) beats P(c1) by more than 0.4 but the answer is c1: 46 hyena and 80 leopard queries over 5 seeds. They look just like the true new animals in that range:
- Their WCCN margin over the next animal is about 0 (0.28 for confident correct answers).
- They have almost no SIFT inliers, and their animal has few photos (median 4 hyena, 10 leopard, against 11 and 29 for confident correct answers).
- Two thirds of the leopard ones have no gallery photo of the query's flank (true new animals: 41%).
- No subgroup of the tail gets above 10% weighted c1 share, and promoting c1 would need more than 50%.

So these errors can't be fixed with MiewID and SIFT: the evidence for the right animal simply isn't there.

Total loss is 0.102 for hyenas and 0.124 for leopards. Ranking among known animals is nearly solved. What's left is deciding known vs new, and leopards whose true animal never makes the shortlist.

Train vs test: a classifier separates train from test MiewID vectors with AUC 0.59 (hyena) and 0.72 (leopard). Gallery vs validation queries gives 0.60–0.62 and 0.65–0.70. So the test set is no more different from train than a validation split is, and alignment methods such as CORAL aren't needed.

## Additional validation experiments

The comparisons use five V3 identity-held-out seeds. Except for higher-gallery-density training (which uses MiewID, prototypes, and the animal classifier on both split types), they use the sub06 feature set. The round-two evaluation is nested by identity: each query's neighborhood features are built from first-round predictions made by models that excluded that query's identity, including predictions for its neighbors.

| Experiment | Hyena MAP@5 change | Leopard MAP@5 change | Decision |
|---|---:|---:|---|
| Round-two query-neighborhood features | +0.0027 (5/5 seeds) | +0.0023 (5/5) | Best overall validation result; used by the default pipeline |
| SIFT inlier spread | +0.0027 (5/5) | +0.0000 (2/5) | Not integrated |
| MLP probability source | −0.0009 (2/5) | +0.0015 (4/5) | Not used; MLP is outside the stated classical-ML rules |
| AS-Norm source | +0.0011 (4/5) | −0.0000 (2/5) | Not integrated |
| Listwise softmax | −0.0024 (1/5) | −0.0003 (1/5) | Rejected |
| Higher-gallery-density training | −0.0546 (0/5) | −0.1079 (0/5) | Rejected |
| Graph diffusion | −0.0005 (2/5) | +0.0013 (3/5) | Too inconsistent; clustering variants were substantially worse |

The default pipeline now writes the round-two test predictions to a versioned CSV and validates them into `submissions/final_submission.csv`. This has not been submitted to Kaggle, so no public-score improvement is claimed.

## Lessons

1. Validation had to be rebuilt twice to stop it from being too easy (near-copies, repeated queries). Even after that it is about 0.02 to 0.03 above the public score.
2. Evidence that uses all photos of an animal at once (the per-animal classifier) carried over to test better than validation predicted: +0.006 there, +0.013 on Kaggle.
3. The losses left are mostly structural. A known animal photographed from a side the gallery lacks looks exactly like a new animal to every feature we can build from MiewID and SIFT.
4. SIFT is strong for leopards and weak for hyenas, and more SIFT work on either species gives little now.
