# Viva prep: likely questions and short answers

Numbers are V3 validation, MAP@5 weighted to new share 0.33, mean over 5 seeds, unless stated otherwise. Details are
in `report/draft.md`. The three components are the global descriptor part (MiewID whitening), the SIFT matching part
and the fusion part. Each of us should be able to answer every question below.

### 1. Summarise your method in 30 seconds.
Whitened MiewID similarity (WCCN) gives a shortlist of 15 candidate identities. RootSIFT with RANSAC adds geometric
evidence when the same flank is visible. Two logistic regressions turn these features, plus label-free test-to-test
features, into P(identity j) and P(new). We sort all 16 options (15 identities + NEW) by probability and keep five.
P(new) is corrected for the test share of new animals, which we estimate by EM. Result: hyena 0.886, leopard 0.860,
against 0.834 / 0.797 for the baseline with V3-tuned thresholds (sub01 as submitted: 0.827 / 0.764).

### 2. What are your three model versions, and how did they score?
v1 (sub01) is the MiewID cosine baseline with a constant NEW threshold. v2 (sub02) is PCA-whitened MiewID with
test-to-test logistic-regression fusion. v3 (sub03) is WCCN plus SIFT fusion. Public scores: 0.74315, 0.81146 and
0.84140. Each step improved the public score (+0.068, then +0.030), in the same order as validation.

### 3. Why not just tune on the public leaderboard?
During development the host showed scores rounded to one decimal (0.7 / 0.8), so the LB couldn't see gains below
~0.1. The public split is also only ~837 images, which gives an SE of ≈ 0.014, and it is 30% of test, so tuning on it
overfits the public part and not the private 70%. We used the LB only as a sanity check.

### 4. How did you build validation without a validation set?
We simulate the test situation on train. 20% of identities are held out as "new", and some encounters of the rest
become known queries. Split V1 was a random image split, and burst frames inflated it: 36% of leopard val queries had
a near-duplicate in the gallery, against 18% in test. Split V2 keeps "encounters" (images with cosine > 0.85)
together, which matches test. Split V3 also caps the number of queries per identity (12 / 16). Without the cap, a
held-out animal brought all its images, which made val queries far more similar to each other than test images are.
Each change came from an unlabelled statistic that we could compare with test.

### 5. How do you avoid leakage in cross-fitting?
Inside each val split, the queries are cut into 5 folds by identity (GroupKFold). Each fold is predicted by a model
trained on the other four, so no query is scored by a model that saw its label or any other query of the same animal.
Feature transforms (centring, PCA, WCCN) are fitted on the gallery only. The test model is trained on the 5 val
splits and never sees a test label. We reviewed this for leakage twice.

### 6. What is WCCN and why does it help?
WCCN is within-class covariance normalisation. We estimate how the descriptor varies between photos of the same
animal ($S_w$, from the gallery labels), then multiply by $S_w^{-1/2}$ before the cosine. Directions where one
animal's photos disagree (pose, light, crop) are shrunk, and stable directions count more. It is metric learning with
a linear projection. We regularise with $S_w + \lambda\,\text{mean eig}\,I$ ($\lambda$ = 0.3), because many
identities have only 1-2 images. Gain: +0.030 hyena / +0.023 leopard on V3, and +0.066 / +0.035 on queries with no
near-duplicate in the gallery.

### 7. Why WCCN rather than LDA?
LDA keeps only $C-1$ directions, the ones that separate the gallery identities. A third of the test animals are new
and are not described by those directions. WCCN keeps all 1,024 dimensions and only re-weights them. On V2: WCCN
0.858 / 0.871 vs LDA 0.851 / 0.865.

### 8. Explain the SIFT pipeline.
First, RootSIFT: L1-normalise each descriptor and take the square root, which turns Euclidean distance into Hellinger
distance. Then nearest-neighbour matching with Lowe's ratio test (d1/d2 < 0.8) in both directions, and mutual
matches. Finally, affine RANSAC (10 px) counts the matches that agree on one transform. Only ~310 shortlisted gallery
images per query are matched (shortlist recall 0.98-0.99), because even the shortlisted cache of 3.58M pairs takes
33 min.

### 9. Why does SIFT help leopards more than hyenas?
Leopard rosettes are distinctive, high-contrast, near-planar patterns, which is what SIFT with RANSAC is good at. SIFT
alone reaches 0.876 for leopards (better than MiewID) but only 0.661 for hyenas. Our likely explanation, which we did
not test directly, is that hyena spots are less distinctive for SIFT. We did measure that 3.5% of hyena shortlist
pairs involve an image with zero keypoints, against 0.9% for leopards. In the fusion, SIFT adds +0.027 for leopards
and +0.004 for hyenas.

### 10. SIFT pair AUC is only ~0.6-0.66. Why use it at all?
It is high-precision and low-recall. ≥ 10 mutual matches occur for 11-13% of same-identity pairs but only
0.03-0.06% of different-identity pairs. When it fires it is almost certain, and when it is silent (other flank, other
pose) it says nothing. So we feed it as log1p(count) and "n images with ≥ 10 matches", and let the LR learn that
asymmetry.

### 11. How is `new_individual` decided?
There is no threshold. The query model gives P(new) and the pair model gives P(j) for 15 candidates. The expected
MAP@5 of a list is $\sum_k P(\text{item}_k)/k$, which is maximised by sorting by probability. So NEW goes at rank 1 if
it is the most likely outcome, and otherwise at the rank its probability earns. NEW ends up in the top 5 for almost
every query, which is cheap insurance.

### 12. What is the prior-shift correction, and how do you know the test new share?
The models are trained on val, where ~40% of queries are new. If the test share π differs, Bayes' rule says to
multiply the odds new : identity by $\frac{\pi/(1-\pi)}{\pi_0/(1-\pi_0)}$. We estimate π with the EM of Saerens et
al. (2002): correct every test P(new) to the current π, set π to their mean, and repeat. On val subsampled to known
shares it is unbiased (0.30 gives 0.30 ± 0.01). On test: hyena ≈ 0.38-0.40, leopard ≈ 0.33. A KDE mixture on the
top-1 score agrees (0.38 / 0.32). Getting it wrong by 0.1 costs ≤ 0.005.

### 13. Isn't using the test images (test-to-test features) cheating?
We use them only without labels. Transductive similarity and clustering are allowed (graph clustering is on the
list), and the spec says a new animal can appear in several test images, which is exactly the structure we use. No
test image is hand-labelled, and nothing external is used. Gain: +0.010 hyena / +0.002 leopard.

### 14. What are the test-to-test features?
- The cosine to the nearest other test image, and how much closer that is than the best train image (a new animal seen
  twice).
- The number of test images closer than the best train image.
- A two-hop score, max over q′ of min(cos(q, q′), score(q′, j)): q looks like q′, and q′ looks like j. It works like
  soft pseudo-labelling.
- Cluster size and cluster vote from agglomerative clustering at cosine 0.6.

### 15. Why logistic regression and not gradient boosting?
We tried HistGradientBoosting: 0.882 / 0.858 vs LR 0.885 / 0.860. There are few training rows per fold, and the
features are close to monotone in the log-odds. LR also gives better-calibrated probabilities, which both the ranking
and the EM prior estimate rely on.

### 16. Where does the model still lose points?
On V3, for leopards 38% of the loss is the true identity missing from the 15
candidates, and 32% is the true identity ranked behind NEW. Most misses are about viewpoint. For 6% of known queries
the gallery has no image of the true identity on the same flank, and those cause 37-48% of the "not in candidates"
losses. SIFT can't fix them, because it never fires on a truth that A ranks 15th or lower. We then tried
viewpoint-coverage features, 30 candidates and a prototype score, but all gains were within noise, so v3 stayed final.

### 17. What did you try that didn't work?
Viewpoint penalties on the scores were flat, because MiewID already separates flanks. Query expansion and DBA were
flat. k-reciprocal re-ranking helped hyena (+0.009) but hurt leopard (−0.011). Mirrored SIFT failed because left and
right flanks aren't mirror images. GBM gave no gain over LR. Hyena LNBNN gave +1.1 pts alone and nothing on top of the
blend. Query-to-query SIFT gave +0.000. Round-2 pseudo-labels were deleted after a code review found an in-sample
leak.

### 18. Why is validation still higher than the LB?
At sub01's thresholds V3 predicts ≈ 0.792, against a public score of 0.74315, a gap of about 0.049. For sub03 the gap
is about 0.030 (≈ 0.871 vs 0.84140). Part of it is LB noise (SE ≈ 0.014). The rest is probably harder known test
queries (other encounters or seasons) and a smaller val gallery. We checked that V3 matches test on every unlabelled
statistic we could compute (top-1 cosine distribution KS 0.031 / 0.040, margins, near-duplicate share) and stopped
there, because the gap can't be measured further without labels.

### 19. How did you use WildlifeReID-10k?
We didn't use its data. It very likely contains our test images with labels, so we never downloaded it. We used only
ideas and reported numbers from the papers. For example, random splits overestimate MiewID by more than 10 points
[WR10k], which motivated our encounter split.

### 20. Is everything within the allowed models and libraries?
Yes. The libraries are numpy, pandas, scipy, scikit-learn, opencv-python (only RANSAC on the given keypoints) and
matplotlib. The methods are PCA, LDA, WCCN (linear metric learning), kNN retrieval, the ratio test, RANSAC, logistic
regression, HGB, agglomerative clustering, KDE and EM. We used no pre-trained models, no features computed from the
images and no deep-learning frameworks. AI assistants helped write the code, which is allowed, but no LLM produced
predictions or labels.

### 21. How can someone reproduce your submission?
Run `python run_all.py`. Its steps are: checks, WCCN scores, SIFT pack and pair features, fusion, prior correction
and CSV, then validation. With the cached SIFT pairs the SIFT step takes ~1 min (other step times: TODO). A cold
build of the SIFT cache takes ~33 min on 8 cores. The output is `submissions/final_submission.csv`.
