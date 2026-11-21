# Report material: open-set re-identification of hyenas and leopards from MiewID and SIFT features

Draft for the written report. Every number comes from our experiment logs or `notes/*.md`, or from data that
`report/make_figures.py` computes. Numbers we don't have yet are marked TODO. Facts taken from the WildlifeReID-10k
paper are tagged [WR10k]. We used only that paper's methods and reported numbers, never its data.

We are a team of three, and we split the work by component. The global descriptor part whitens the MiewID vectors
(`notes/A.md`). The SIFT matching part adds keypoint evidence (`notes/B.md`). The fusion part combines both and decides
where `new_individual` goes (`notes/D.md`). The literature notes are in `notes/research.md`. We submitted three model
versions: v1 is the MiewID baseline (sub01), v2 is PCA-whitened MiewID with test-to-test logistic-regression fusion
(sub02), and v3 is WCCN plus SIFT fusion (sub03).

## 1. Problem and data

Each test image shows a spotted hyena or a leopard. For each image we submit up to five labels in order of
confidence. A label is either a training identity of the same species or `new_individual` for an animal that is not
in the training catalogue. The metric is MAP@5:

$$\text{MAP@5} = \frac{1}{N}\sum_{i=1}^{N}\sum_{k=1}^{\min(5,n_i)} \frac{\mathbf 1[\hat y_{i,k}=y_i]}{k},$$

so a correct label at rank $k$ earns $1/k$. The public leaderboard uses a random 30% of the test images (≈ 837)
and the private leaderboard uses the other 70%.

We never see the images, only two kinds of features computed from them:
- the MiewID global descriptor, one 2,152-d float vector per image (9,954 images);
- SIFT, up to 500 keypoints per image, each with an $(x,y)$ position and a 128-d uint8 descriptor.

Exploratory analysis (`eda.py`, Figure 1):

| | hyena | leopard |
|---|---|---|
| train images | 1,912 | 5,251 |
| test images | 1,217 | 1,574 |
| train identities | 205 | 345 |
| images per identity: median / max | 6 / 73 | 3 / 391 |
| identities with 1 image | 3 | 99 |
| identities with ≥ 21 images | 19 | 43 |
| left/right flank share: train / test | 82.8% / 86.4% | 63.6% / 73.7% |

- Leopards are much more skewed: there are 99 singleton identities, and one identity has 391 images.
- Viewpoint is mostly the left or right flank. Leopards also have many front (721) and back (870) training images.
  Viewpoint is missing for 136 train / 42 test images, all of them leopards.
- SIFT: 61 train / 35 test images have no keypoints at all. 17.8% (train) / 23.0% (test) of images have fewer than
  500, and 4.4% / 6.3% have fewer than 50.
- MiewID cosine from each test image to its nearest same-species train image, percentiles 5/25/50/75/95:
  hyena 0.39 / 0.45 / 0.52 / 0.67 / 0.81, leopard 0.38 / 0.44 / 0.54 / 0.69 / 0.84. The spread is wide, which
  suggests that many test images are new animals (Figure 2).
- The train + test sizes match the public source datasets (hyena 1,912 + 1,217 = 3,129 images / 256 ids [WR10k];
  leopard ≈ 6,806 / 430 ids [WR10k]). If every original identity appears, the test set would contain about 51 new
  hyenas and 85 new leopards. We used this only as a rough prior and never as data.

![images per identity](figures/fig1_images_per_identity.png)

*Figure 1: training images per identity. Most hyenas have 3 to 10 images. Leopards have many singletons and a long
tail.*

## 2. Validation design

There is no validation file. During development the public leaderboard showed scores rounded to one decimal (0.7
meant [0.65, 0.75)), even in the CSV download, so it could only catch large errors. We made all model choices on our
own validation. The host showed exact scores later (Section 4.4).

We changed the split twice. Each time, the change came from comparing unlabelled statistics of the validation queries
with the same statistics of the test images. The split names V1 to V3 are separate from the model versions v1 to v3.

### Split V1: random open-set split
`common.make_split`, per species, 5 seeds. 20% of the identities are held out completely, and their images become
`new_individual` queries. Of the remaining identities, 25% of the images become known queries, and every identity
keeps at least one gallery image. The baseline here is sub01 as submitted (MiewID cosine, thresholds 0.52 / 0.62, tuned
on V1): hyena 0.862 ± 0.007, leopard 0.864 ± 0.012 (0.8624 / 0.8639 in the sub01 notebook).

The problem was near-duplicate burst frames. A random image split puts consecutive frames of one sighting in both the
gallery and the queries. Known val queries with a top-1 cosine above 0.8 made up 17.6% (hyena) / 35.7% (leopard) of
the split, against only ~7.9% / ~17.8% of the test images. The test split looks encounter-based. [WR10k] reports the
same effect for MiewID: random splits overestimate accuracy by more than 10 points compared with time-aware splits.

### Split V2: encounter split
Images of one identity that are linked by MiewID cosine > c (connected components) form one "encounter", and an
encounter goes entirely to the gallery or entirely to the queries. We chose c = 0.85 because it makes the
near-duplicate share match test (hyena 8.4% vs 7.9%, leopard 19.4% vs 17.8%). MAP@5 is also reweighted so that new
queries make up the estimated test share: $\text{MAP}_w = \pi\,\text{MAP}_{\text{new}} + (1-\pi)\,\text{MAP}_{\text{known}}$.
Baseline with thresholds re-tuned on V2 (uncapped queries): hyena 0.829 ± 0.007, leopard 0.831 ± 0.021.

The next problem was that val queries repeat each other far more than test images do. A held-out identity brings all
its images into the queries (for a leopard, up to hundreds), so the label-free test-to-test features (Section 3.4)
looked far more useful on val than they could be on test. For example, the mean cosine from a leopard query to its
nearest other query was 0.70 in val and 0.61 in test. With those features, the leopard model's estimate of the new
share on test was 0.21, against 0.43 without them.

### Split V3: V2 plus a per-identity query cap
At most 12 (hyena) / 16 (leopard) queries per identity. We picked the caps so that three unlabelled statistics of the
val queries match the test queries: the mean nearest-other-query cosine, that cosine minus the best gallery cosine,
and the number of queries closer than the best gallery image (`fusion.cap_stats()`). The assumed test new share is
$\pi$ = 0.33 for both species, from the fusion part's EM estimate (Section 3.5). Baseline with thresholds re-tuned
on V3: hyena 0.834 ± 0.006, leopard 0.797 ± 0.016. sub01 as submitted (thresholds 0.52 / 0.62) scores 0.827 / 0.764
on V3.

As a check, we fitted the new share $\pi$ to the test top-1 cosine distribution as a mixture of the V3 val known and
new distributions. c = 0.85 gives the best fit (Kolmogorov-Smirnov 0.031 / 0.040), with π ≈ 0.31 for both species,
which agrees with 0.33. We stopped changing the split at this point.

![top-1 cosine](figures/fig2_top1_cosine.png)

*Figure 2: top-1 MiewID cosine to the gallery. The test distribution looks like a mixture of the val "new" and
"known" curves. The new-share estimate uses exactly this.*

### Remaining gap to the leaderboard
At sub01's own thresholds, V3 predicts ≈ 0.792 (pooled by the test species counts), and sub01 scored 0.74315 on the
public LB. So V3 is optimistic by about 0.049. For sub03 the gap is about 0.030 (V3 ≈ 0.871 pooled vs 0.84140). Part
of the gap is LB noise (≈ 837 images, SE ≈ 0.014). The rest can't be measured without labels. Likely causes are
harder known test queries (other encounters or seasons) and the smaller val gallery (~60% of train).

### Leakage rules
Everything learned (centring, PCA, WCCN, calibration models) is fitted only on the gallery of each split, and for
test on all of train. Test images are used only without labels: test-to-test similarity, the EM prior estimate and the
query-cap statistics. We reviewed the whole pipeline for leakage twice.

## 3. Methods

### 3.1 Baseline
L2-normalise the MiewID vectors and use cosine similarity. An identity's score is the maximum over its gallery images.
`new_individual` is inserted as an extra "identity" with a constant score $t$ per species, tuned on validation (hyena
0.50, leopard 0.52 on V3), and the top 5 are kept. sub01 was submitted with thresholds 0.52 / 0.62, tuned on V1.

### 3.2 Global descriptor part: WCCN whitening of MiewID
Plain cosine is dominated by the high-variance directions of the descriptor. Pose, lighting and crop often live
there, so photos of the same animal can disagree in exactly the directions that weigh most. WCCN (within-class
covariance normalisation) learns a linear metric that shrinks the directions in which photos of the same animal vary,
using the gallery labels.

1. Signed square root, then centre on the gallery mean and L2-normalise: $\tilde x = \text{L2}(\text{sign}(x)\,|x|^{1/2} - \mu)$.
   The square root damps a few very large ("bursty") coordinates.
2. PCA to $d = 1024$ dimensions (fitted on the gallery): $z = P^\top \tilde x$.
3. Within-identity covariance with ridge regularisation:
   $$S_w = \frac{1}{N - C}\sum_i (z_i - m_{c(i)})(z_i - m_{c(i)})^\top + \lambda\,\frac{\operatorname{tr} S_w}{d}\,I,\quad \lambda = 0.3$$
4. Whiten and compare by cosine: $u = \text{L2}(S_w^{-1/2} z)$, $s(q,g) = u_q^\top u_g$, identity score = max over its images.

The regulariser is needed because many identities have only 1-2 images, so $S_w$ is poorly estimated, and
unregularised whitening hurts. WCCN beat LDA because LDA keeps only the $C-1$ directions that separate the gallery
identities, while a third of the test animals are new and those directions do not represent them. WCCN keeps all $d$
directions and only re-weights them. The result is stable for $d \in [512, 1500]$ and $\lambda \in [0.1, 1]$. The gain
does not come from near-duplicates: on known queries with no same-identity gallery image above cosine 0.7, closed-set
MAP@5 rises by +0.066 (hyena) / +0.035 (leopard).

Version v2 (sub02) used an earlier PCA-whitened MiewID from this part instead of WCCN.

### 3.3 SIFT matching part: RootSIFT, ratio test and RANSAC
Two photos of the same flank show the same spots in the same spatial arrangement. We test both properties.
1. RootSIFT: $d \leftarrow \sqrt{d/\lVert d\rVert_1}$. The Euclidean distance between RootSIFT vectors equals the
   Hellinger distance between the original histograms, so a few large bins count less. All 500×500 distances of a pair
   come from one matrix product.
2. Lowe's ratio test: keep a match only if $d_1/d_2 < 0.8$ (nearest vs second-nearest descriptor), in both directions.
   Repeated texture such as fur or grass has many near-equal candidates and is rejected. Mutual matches pass in both
   directions and are each other's nearest neighbour.
3. Affine RANSAC (`cv2.estimateAffine2D`, 10 px, 2,000 iterations): the inlier count is the size of the largest set
   of matches that agree on one affine transform. Wrong matches rarely agree on a single transform.
4. Shortlist: SIFT is expensive, so each query is matched only against the top-100 gallery images by MiewID cosine
   plus the top-3 images of each of the top-100 identities (~310 images per query). Shortlist recall on known val
   queries is 0.991 (hyena) and 0.985 (leopard). The full cache holds 3.58M unique pairs (33 min on 8 workers), and
   these are reused across seeds.

The features are symmetric in the pair (matching runs in both directions), so each train-train pair is computed once.
Tuning was done on a separate sample. Ratio 0.8 was best, RootSIFT was slightly better than raw SIFT, affine was
about as good as a homography and about 20× faster, and `mutual` was the best single feature.

SIFT is a high-precision, low-recall signal. Among shortlist pairs, P(mutual ≥ 10 | same identity) = 0.115 (hyena) /
0.132 (leopard), while P(mutual ≥ 10 | different) = 0.0003 / 0.0006. When it fires it is almost always right. When it
is silent it tells us nothing, because most same-identity gallery images show another side or pose. The fusion
therefore uses it through $\log(1+\text{count})$ and the number of images with ≥ 10 matches, not as a linear
similarity.

### 3.4 Fusion part: cross-fitted logistic regression
In this section, A means the WCCN scores from the global descriptor part and B means the SIFT counts.

For each query we take the K = 15 best identities by the primary score (A) as candidates.

The pair features $\phi(q,j)$ for query $q$ and candidate identity $j$ are computed per score source (A, B mutual,
B inliers): the max over the identity's images, the mean of the best two, the mean, and the gap to the query's best
identity. We also add the candidate's rank, $\log$(number of gallery images), viewpoint compatibility (+1 same
viewpoint, −1 opposite flank, 0 otherwise; for the best image and averaged over the identity), and for SIFT the number
of images with ≥ 10 matches.

The query features $\psi(q)$ are the top-1 and top-2 scores, their margin, whether the viewpoint is missing, and the
number of identities on which SIFT fires.

The test-to-test features are label-free. All test queries are looked at together, without labels:
- `qq1`, the cosine to the nearest other query, and `qq1 − top1`. A query that is much closer to another test image
  than to any train image is probably a new animal that appears several times in test.
- `n_closer`, the number of other queries closer than the best train image.
- The two-hop score $th(q,j) = \max_{q' \ne q} \min(\cos(q,q'),\, s(q',j))$: q looks like q′, and q′ looks like
  identity j. This works like soft pseudo-labelling, with a weight the model learns.
- Average-linkage agglomerative clustering of the queries at cosine 0.6: cluster size, whether another member has a
  better train match, and the cluster's mean score for identity j.

Two logistic regressions (standardised features, $C = 1$) turn these into probabilities:
- the pair model $p_{qj} = \sigma(w^\top \phi(q,j)) \approx P(\text{label}(q) = j)$, trained on all (query,
  candidate) rows. For a new query, all of its rows are negatives;
- the query model $p^{\text{new}}_q = \sigma(v^\top \psi(q)) \approx P(\text{label}(q) = \text{new})$.

Cross-fitting prevents leakage. Within each val split, the queries are divided into 5 folds by identity
(`GroupKFold`). Each fold is predicted by a model trained on the other four, so no query is scored by a model that saw
its label or any image of its identity as a training query. For test, the models are trained on the pooled 5 val
splits and applied with the full train gallery. A check that mimics this gallery-size shift on val cost little (hyena
0.845 vs 0.847, leopard 0.866 vs 0.870, uncapped V2).

### 3.5 Placing `new_individual`: probability ranking and prior-shift EM
For one query, the expected MAP@5 of a list is $\sum_{k=1}^5 P(\text{item}_k \text{ correct})/k$. The labels are
mutually exclusive and $1/k$ decreases in $k$, so by the rearrangement inequality the expectation is maximised by
sorting all candidates by probability. We put the 15 identity probabilities and $p^{\text{new}}$ in one list, sort it,
and keep 5. NEW lands at rank 1 when it is the most likely outcome and lower otherwise, so there is no hand-set
threshold.

The models are trained where a share $\pi_0$ of the queries is new (≈ 0.4 in val), but test has an unknown share
$\pi$. By Bayes' rule only the class prior changes, so the odds must be rescaled:
$$\frac{P(\text{new})}{P(j)} \;\leftarrow\; \frac{P(\text{new})}{P(j)}\cdot\frac{\pi/(1-\pi)}{\pi_0/(1-\pi_0)}.$$

We estimate π from the unlabelled test posteriors with the EM algorithm of Saerens et al. (2002):
$$\tilde p_i(\pi) = \frac{p_i\,\pi/\pi_0}{p_i\,\pi/\pi_0 + (1-p_i)(1-\pi)/(1-\pi_0)},\qquad \pi^{(t+1)} = \frac1N \sum_i \tilde p_i(\pi^{(t)}).$$
On val subsampled to a known share, the estimator is unbiased (true 0.30 gives 0.30 ± 0.01). As a cross-check we
fitted a two-component mixture on the top-1 score, with KDE class densities. Test estimates for the final model are
hyena ≈ 0.38-0.40 and leopard ≈ 0.33 (KDE mixture 0.38 / 0.32). Assuming a share that is off by 0.1 costs ≤ 0.005
MAP@5. Each species' submission is corrected to its own EM estimate. On test, the final model ranks NEW first for
43.8% (hyena) / 44.3% (leopard) of images.

## 4. Results

### 4.1 Ablation (V3, MAP@5 weighted to π = 0.33, mean ± std over 5 seeds)

| Pair-feature sources | no test↔test (hyena / leopard) | + test↔test (hyena / leopard) |
|---|---|---|
| Baseline MiewID, V3-tuned threshold | 0.834 ± 0.006 / 0.797 ± 0.016 | |
| Baseline A (WCCN), constant threshold | 0.864 ± 0.007 / 0.821 ± 0.017 | |
| Blend A + w·log1p(mutual), constant threshold | 0.868 ± 0.007 / 0.850 ± 0.011 | |
| LR: A | 0.872 / 0.830 | 0.882 / 0.833 |
| LR: MiewID + B | 0.855 / 0.850 | 0.860 / 0.850 |
| **LR: A + B (final, D2)** | 0.876 / 0.857 | **0.886 ± 0.010 / 0.860 ± 0.013** |
| LR: A + MiewID + B (+ query↔query SIFT) | 0.875 / 0.859 | 0.885 / 0.860 |

D2 is the fusion model submitted as sub03 (v3). A over MiewID adds +0.02 (hyena) / +0.01 (leopard), B adds
+0.004 / +0.027, and the test-to-test features add +0.010 / +0.002. Raw MiewID next to A and query-to-query SIFT add
nothing. The fused LR beats the simple blend by +0.018 / +0.010.

![ablation](figures/fig3_ablation.png)

*Figure 3: validation MAP@5 for the ablation steps (error bars = std over 5 seeds).*

### 4.2 Global descriptor transforms (V2, weighted 0.30 / 0.50)

| Method | hyena | leopard |
|---|---|---|
| L2 cosine (baseline, V2-tuned) | 0.830 ± 0.006 | 0.831 ± 0.021 |
| signed sqrt + centre + L2 | 0.831 | 0.851 |
| PCA-whiten 1024 | 0.850 | 0.853 |
| LDA (shrinkage 0.6) | 0.851 | 0.865 |
| **WCCN** | **0.858 ± 0.010** | **0.871 ± 0.018** |
| WCCN + max/prototype mix | 0.857 | 0.878 ± 0.015 |
| WCCN + flank penalty / QE / DBA | flat | flat |
| WCCN + k-reciprocal (k1=6) | 0.867 | 0.860 |

On V3 the baseline with V3-tuned thresholds gives 0.834 / 0.797 and WCCN gives 0.864 ± 0.007 / 0.820 ± 0.016.

### 4.3 SIFT (V2 / V3)
SIFT alone (`mutual`, V2) gives hyena 0.661 ± 0.016 and leopard 0.876 ± 0.011. That is better than MiewID for
leopards and much worse for hyenas. The blend cos + w·log1p(SIFT) on V3 takes hyena from the V3-tuned baseline 0.834 to 0.841 and leopard
from 0.797 to 0.840. The leopard gain does not come only from near-duplicates: on V2 queries whose best cosine is
below 0.8, closed-set MAP@5 goes from 0.820 to 0.869.

### 4.4 Public leaderboard

| Submission | Version | Model | Val (hyena / leopard) | Public LB |
|---|---|---|---|---|
| sub01 | v1 | MiewID baseline | V3 0.827 / 0.764 as submitted (V2-tuned baseline 0.828 / 0.830) | 0.74315 |
| sub02 | v2 | LR fusion: A (PCA-whitening, interim) + MiewID + test↔test | V2 0.879 / 0.857 | 0.81146 |
| sub03 | v3 | **D2: LR fusion A (WCCN) + B + test↔test** | V3 0.886 / 0.860 | 0.84140 |

The public score rose by +0.068 from v1 to v2 and by +0.030 from v2 to v3. The order matches validation. Private LB:
TODO (after the deadline).

## 5. Error analysis (D2 out-of-fold predictions on V3)

| Share of MAP@5 loss | hyena (0.884) | leopard (0.860) |
|---|---|---|
| known, true id ranked 2–5 behind NEW | 35% | 32% |
| known, true id not in the K = 15 candidates | 19% | **38%** |
| known, in candidates but not in the top 5 | 20% | 15% |
| new, NEW ranked 2–5 | 15% | 11% |
| known, wrong id first | 9% | 5% |
| new, NEW missing from top 5 | 2% | 0% |

![loss breakdown](figures/fig4_loss_breakdown.png)

*Figure 4: where the final model loses MAP@5 on validation.*

- Candidate recall (the truth among A's top-K identities) is hyena 0.967 / 0.984 / 0.991 at K = 15 / 30 / 50 and
  leopard 0.921 / 0.940 / 0.956. SIFT never fires (≥ 10 mutual) on a true identity that A ranks 15th or lower, so SIFT
  cannot rescue these misses.
- Viewpoint explains most of the misses. For 6% of the known queries, the gallery has no image of the true identity on
  the same flank. Those queries cause 48% (hyena) / 37% (leopard) of the "not in candidates" losses. Leopard queries
  with a non-flank view (front/back/up/down/none) are 31% of known leopard queries but cause 44-56% of the leopard
  misses. Much of the remaining loss is structural, because the gallery has no comparable view of that animal.

## 6. Extra fusion features after the error analysis

Following the error analysis, the fusion part tried three additions on V3 (LR + test-to-test): viewpoint-coverage
features (does the candidate have a gallery image on the query's flank?), K = 30 candidates instead of 15, and a
prototype score (cosine to each identity's mean WCCN embedding).

| Cell | hyena | leopard | paired diff vs D2 (hyena / leopard) |
|---|---|---|---|
| D2 (A + B, K15) | 0.886 ± 0.010 | 0.860 ± 0.013 | |
| + vp | 0.884 ± 0.009 | 0.857 ± 0.013 | −0.002 ± 0.002 / −0.003 ± 0.002 |
| + vp + K30 | 0.885 ± 0.009 | 0.861 ± 0.013 | −0.000 / +0.001 |
| + vp + K30 + proto | 0.888 ± 0.008 | 0.861 ± 0.013 | +0.003 ± 0.004 / +0.002 ± 0.002 |
| + proto (K15, no vp) | 0.886 ± 0.010 | 0.860 ± 0.013 | |
| + proto + K30 (no vp) (D3) | 0.887 ± 0.010 | 0.862 ± 0.014 | +0.002 ± 0.005 / +0.002 ± 0.001 (leopard 5/5 seeds up) |

All changes are within noise. K = 30 moves known truths from "not in candidates" to "in candidates but not in the top
5", so the net gain is about zero. The viewpoint features did not shrink the largest bucket ("NEW ranked above the
truth"): a known animal with no same-flank gallery image looks new to every feature, and pushing NEW down costs as
much on new queries as it gains on known ones. GBM was still not better than LR. D3 was not submitted, and D2 (sub03)
stays the final model.

## 7. What didn't work

| Idea | Result | Why (our reading) |
|---|---|---|
| Opposite-flank penalty / exclusion on A scores | V2 0.856 / 0.873 (penalty), 0.852 / 0.874 (exclusion) vs WCCN 0.858 / 0.871: flat | MiewID already gives opposite flanks low scores, and hard exclusion hurts hyenas |
| α-query expansion, label-aware DBA | 0.859 / 0.872 and 0.858 / 0.872: flat | the gallery neighbours add little beyond the max over identity images |
| k-reciprocal re-ranking | hyena +0.009, leopard −0.011 (V2, k1 = 6); leopard 0.859 at k1 = 20 | it overlaps with the fusion part's test↔test features; large leopard identities dominate the reciprocal sets |
| Mean / prototype aggregation | mean: leopard 0.698 | big leopard identities contain very different-looking photos |
| Mirrored SIFT (flip descriptors + x) | same-identity left-vs-right pairs: median 3 inliers (noise) | left and right flanks have different patterns, not mirror images |
| Gradient boosting (HistGradientBoosting) instead of LR | 0.882 / 0.858 vs LR 0.885 / 0.860 | few rows per seed; the features are already near-monotone |
| Hyena one-vs-many LNBNN SIFT voting | +1.1 pts alone (within ~1.5 std), nothing on top of the pairwise blend | hyena SIFT is weak in general (SIFT alone 0.661) |
| Query↔query SIFT as extra test↔test features | +0.000 (0.885 / 0.860) | MiewID test↔test features already capture these links |
| Round-2 pseudo-labelling | +0.002–0.003, and a code review found that its training used in-sample predictions | deleted |
| Homography RANSAC | about equal to affine, ~20× slower | |

## 8. Limitations
- V3 is still optimistic compared with the public LB, by about 0.049 for sub01 and 0.030 for sub03. During
  development the LB showed only one decimal, so we couldn't measure improvements smaller than ~0.1 on it, and all
  choices rest on validation.
- For about 6% of known queries the gallery has no same-flank image of the true identity. No similarity method fixes
  that, and the model tends to call these queries new.
- The EM estimate of the new share depends on the calibration of $p^{\text{new}}$ carrying over from val to test. The
  sensitivity analysis bounds the cost at ≤ 0.005 per 0.1 error.
- The test-to-test features depend on how the test set is composed. The query cap matches val to test on unlabelled
  statistics, but it can't guarantee the same behaviour.
- The val gallery is smaller than the real one (~60% of train), and the test models are trained on val splits. The
  shift check found only a small cost.
- The SIFT cache takes 33 min on 8 cores. We did not try leopard LNBNN or larger shortlists.

## 9. Rule compliance
- We used only the provided MiewID vectors and SIFT keypoints and descriptors. We computed no features from the images
  (no script reads the image folders that come with the Kaggle download), and we used no pre-trained model.
- All models are from the allowed list. The global descriptor part uses cosine/kNN retrieval, PCA, LDA and WCCN
  (metric learning with a linear projection). The SIFT matching part uses nearest-neighbour matching, the ratio test
  and RANSAC on the provided SIFT. The fusion part uses logistic regression, gradient boosting (sklearn
  HistGradientBoosting, for comparison only), agglomerative clustering, KDE and EM.
- Libraries: numpy, pandas, scipy, scikit-learn, opencv-python (only `estimateAffine2D` / `estimateAffinePartial2D`
  for RANSAC on the provided keypoints) and matplotlib. No deep-learning framework and no AutoML.
- No external data. WildlifeReID-10k very likely contains our test images with labels, so we never downloaded or used
  it. We used only methods and reported numbers from papers, tagged [WR10k] where they come from that paper.
- The test set was used only without labels (test-to-test similarity, clustering, the EM prior estimate, matching the
  val query density). Nothing was hand-labelled. Predictions come only from the models above.
- The code was written with AI coding assistants, which the course allows. No language model generated predictions or
  labels.
- We shared no code or predictions with other teams.

## References
- MiewID: arXiv 2412.05602.
- WildlifeReID-10k: arXiv 2406.09211 [WR10k].
- WildFusion (calibrated fusion of global and local scores): arXiv 2408.12934.
- HotSpotter / LNBNN: Crall et al. 2013 (arXiv 2508.17605).
- k-reciprocal re-ranking: Zhong et al., CVPR 2017 (arXiv 1701.08398).
- Saerens, Latinne, Decaestecker (2002), "Adjusting the outputs of a classifier to new a priori probabilities".
- Lowe (2004), SIFT and the ratio test; Arandjelović & Zisserman (2012), RootSIFT.
- Bishop, *Pattern Recognition and Machine Learning*.
