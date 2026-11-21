# Literature notes: hyena and leopard re-ID with MiewID descriptors and SIFT

How these notes were made: we read only abstracts and HTML renderings through a summariser tool, and did not check
tables against the full text. Anything marked "(memory)" comes from background knowledge and was not verified. We
used nothing from the WildlifeReID-10k data or label files. Facts from the WildlifeReID-10k paper are tagged `[WR10k]`.

## 1. MiewID (arXiv 2412.05602) https://arxiv.org/abs/2412.05602
- Method: one EfficientNetV2 embedding net for 49 species / 37K individuals / 225K images, trained with sub-center
  ArcFace with dynamic margins. Zero-shot, it beats MegaDescriptor by 19.2% average top-1 on unseen species. The
  multi-species model beats per-species models by 12.5% average top-1.
- Embedding size: the main text says 2,048, but Appendix A.1 lists 2,152, and the paper does not reconcile the two.
  Our 2,152-d vectors match the appendix. They may be 2,048 dims plus extra concatenated dims, but this is unverified.
  It is worth checking whether the last 104 dims behave differently, for example in variance or scale.
- Comparison: ranked by cosine distance. We found no statement about L2 normalisation. Input is 256x256 in the
  experiments and 440x440 in production.
- Table 2 (top-1 %): hyena 71.0 multi-species / 58.9 leave-one-out / 49.7 single-species; leopard 77.8 / 61.3 / 69.4.
  Table 1: 2,948 hyena annotations, 498 ids; 6,052 leopard annotations, 848 ids.
- Open set: the paper defines no threshold and reports top-k accuracy only.
- Use for us: compare by cosine (L2-normalise, then dot product). Expect raw 1-NN top-1 of around 70-78% as the
  baseline to beat. Those numbers were on MiewID's own splits, so they are only a rough guide. Test whether the extra
  104 dims help or hurt.
- Allowed? Yes. The descriptor is provided data, and cosine/kNN is retrieval.

## 2. WildlifeReID-10k (arXiv 2406.09211) [WR10k] https://arxiv.org/abs/2406.09211
- [WR10k] 37 datasets resampled into ~10K ids, ~33 species and >140K images, with time-aware and similarity-aware
  splits to reduce leakage.
- [WR10k] Closed set: 1-NN on train embeddings (ArcFace) or max logit (CCE), with metrics mTop1, mTop5 and BAKS. Open
  set: an image is labelled "new individual" if its confidence is below t_new. ArcFace models use Nearest Mean Score
  (NMS), and CCE models use MSP / MLS. About 5% of identities are held out as unknown. Metrics are BAUS, AUROC and
  TNR@95TPR, and the combined score is sqrt(BAKS*BAUS).
- [WR10k] Table 1: HyenaID2022 3,129 images / 256 ids; LeopardID2022 6,806 / 430 ids. We found no per-dataset hyena
  or leopard results in the text we could read.
- [WR10k] Table 6 (MiewID-msv3): with timestamps, closed BAKS is 81.5 on a random split vs 69.2 on a time-aware split,
  and open BAUS 72.6 vs 55.9. Leakage-free splits cost more than 10 points, so random-split CV should not be trusted.
- Use for us: validate with time- or similarity-aware CV (cluster near-duplicate images and keep clusters together).
  Threshold on the max class score, NMS-like (similarity to the nearest class mean or prototype).
- Allowed? Yes, for the paper's ideas only. Do not touch the dataset itself.

## 3. WildFusion (Cermak et al., arXiv 2408.12934) https://arxiv.org/abs/2408.12934 (HTML read)
- Calibration: s_hat = f_cal(s) in [0,1] estimates P(same individual) for a pair. Platt scaling is a 1-variable
  logistic regression. Their method is isotonic regression followed by PCHIP interpolation through the bin centres,
  which is strictly increasing and handles ties. Calibration pairs come from a validation split; how the pairs are
  built is not fully specified. In the ablation, isotonic is slightly better than logistic on average (84.0 vs 83.9
  mean accuracy over 17 datasets), and logistic is much worse on NyalaData (-6.5). With only 10 labelled images
  (mu fixed at 0.5) they still get 79.5, and gains level off at around 200 samples.
- Fusion: s_F = sum_i w_i s_hat_i with equal weights w_i = 1/n, a plain average of the calibrated scores.
- Local score: the count of matches with confidence > mu (mu from 0.4 to 0.6 is robust for local only, and 0.4 to 0.8
  with global). Matchers: LoFTR, and LightGlue with SuperPoint/DISK/ALIKED, <=512 keypoints, 512x512 images. Deep
  matchers are not allowed for us, but the calibration and fusion logic is.
- Shortlist: a cheap global score (MegaDescriptor/DINOv2) picks B candidates per query for the expensive matching.
  B=300 roughly matches full comparison, and B=1000 slightly beats all-vs-all because it avoids false-positive
  matches. About 200 reaches the peak on a 6,063-image database (>30x speedup).
- Numbers (top-1, 17 datasets): MegaDescriptor-L 75.5; WildFusion all 84.0 (+8.5, Table 3); local only 78.5. Table 4:
  MD-L + LG-ALIKED 83.0, + LoFTR 81.4, all 84.0.
- Use for us: (a) shortlist the top B (B~50-300) identities or images by MiewID cosine and run SIFT matching only
  there; (b) turn cosine and SIFT inlier counts into calibrated probabilities with sklearn IsotonicRegression or
  LogisticRegression on same-id vs different-id train pairs, separately per species, then average. Calibrated scores
  also give a principled threshold for new_individual (see section 6).
- Allowed? Yes. Isotonic and logistic regression and SIFT+RANSAC are all on the allowed list.

Related: "Calibrated Similarity and Graph Clustering for Open-Set Animal Re-ID" (arXiv 2608.02469, AnimalCLEF26, on
lynx, salamander, turtle and lizard; no hyena or leopard) https://arxiv.org/abs/2608.02469 (HTML read):
- Pipeline: WildFusion (MiewID + ALIKED/LightGlue + DISK/LightGlue, IsotonicCalibration, B=256, averaged). The queries
  are then clustered: optional k-reciprocal re-ranking (k1, k2, lambda), a sparse graph with similarity threshold
  tau_CW, a kNN limit and k-core, then Chinese Whispers (T iterations) to get clusters without a preset count. To
  attach a known identity, the per-identity score is the mean of the top-r reference scores. A query is attached only
  if its best score is >= tau_attach and its margin over the second-best identity is >= tau_margin. Votes are pooled
  per cluster, and clusters without confident votes become new individuals. Hyperparameters were tuned with Optuna on
  a 70/30 reference/query split of known ids (objective 0.6 ARI + 0.4 V-measure).
- ARI public/private: MiewID only 0.648/0.576; with the Chinese Whispers pipeline 0.719/0.667; final ensemble
  0.721/0.704.
- Use for us: this closely matches our test-to-test structure, where new individuals repeat in test. It belongs to the
  fusion part. Replace Chinese Whispers with networkx connected components, Louvain or agglomerative clustering (all
  allowed). Simulate "new" by hiding 15-20% of train ids in validation to tune tau_attach and tau_margin.
- Allowed? Yes. Graph clustering is listed; the SAM/ALIKED/LightGlue parts are not.

## 4. Spotted (arXiv 2607.00804) https://arxiv.org/abs/2607.00804 (HTML read)
- A human-in-the-loop framework that uses location and time. Datasets: LeopardID102 (717 imgs/102 ids),
  SpottedHyenaID109 (704/109) and SpottedHyenaID415 (1,871/415). Baselines are HotSpotter, MegaDescriptor and MiewID.
  Top-5 gains are +9/+2/+9 pp over the best baseline (MiewID) and +28/+24/+31 pp over MegaDescriptor. HotSpotter is
  competitive at top-1 but levels off at larger k.
- Learned head: a frozen backbone with a residual low-rank MLP (down- then up-projection), trained with a weighted L2
  loss so that cosine similarity agrees with spatio-temporal feasibility pseudo-labels (lambda_p=1, lambda_n=2, Adam
  1e-3, 300 full-batch epochs). Fusion: S = S_im (elementwise) S_loc, with S_loc = exp(-s * dx/dt) and s=1.
- We have no camera or time metadata, so S_loc is unusable. Two pieces transfer: a light projection head on frozen
  MiewID features (low-rank, cosine loss), and the observation that fusing with side information helps top-5 more than
  top-1.
- Use for us: the global descriptor part can fit a linear or low-rank projection on MiewID (LDA, or metric learning
  with a linear map). Test images from the same event or sequence may be near-duplicates, and test-to-test similarity
  captures this.
- Allowed? Linear projection and LDA, yes. Re-extracting features with any frozen foundation model, no.

## 5. HotSpotter / LNBNN / SIFT (arXiv repost 2508.17605 of Crall 2013) https://arxiv.org/abs/2508.17605
- LNBNN: for a query descriptor q, find k+1 NNs in the database (an index of all train descriptors, labelled by
  identity). Score the first k with the (k+1)-th as the background normaliser:
  score(d_p) = ||d_{k+1}-q||^2 - ||d_p-q||^2. Per identity, keep the best match per query descriptor and sum the
  scores. Variants: ratio, log-ratio, count. One-vs-many is "on par" with one-vs-one in accuracy but many times faster
  (Grevy's 3-4 s vs 72-79 s per query).
- Ratio test (one-vs-one): keep a match if the NN-dist^2 ratio > 1.6^2, i.e. d2/d1 > 1.6 (equivalent to d1/d2 < 0.625
  in L2 terms). RootSIFT is the elementwise sqrt of L1-normalised SIFT. It gave no significant advantage over plain
  SIFT on their data.
- Spatial verification: RANSAC on the top-50 shortlisted images, an affine transform per match, inlier threshold 10%
  of the image diagonal. They report that spatial re-ranking helps only a little. Results: Grevy's zebra top-1 95%,
  top-5 98%; plains zebra >99%; jaguar and giraffe perfect. HotSpotter uses ~400-2,700 descriptors per image, while we
  have <=500 on small crops.
- Homography vs affine (our own judgement, not from a source): flanks are not planar, so use a partial-affine or
  similarity model (cv2.estimateAffinePartial2D, RANSAC reprojection threshold ~3-5% of the crop size) rather than a
  full homography, and count inliers.
- Use for us, in the SIFT matching part: build a faiss index of all train SIFT descriptors with identity labels. For
  each test image, let LNBNN vote per identity with k~5 and normalise by the number of keypoints. Optionally verify the
  top-20 images with partial-affine RANSAC. Apply RootSIFT, which is cheap. Restrict matching to the same species and a
  compatible viewpoint: left and right do not match, and mirror-flipped descriptors are not valid for SIFT.
- Allowed? Yes (classical keypoint matching, OpenCV for matching only, faiss).

## 6. Open-set decision and placing new_individual
- [WR10k] A threshold t_new on a confidence score (NMS / MSP / MLS); ~5% of ids held out; combined metric
  sqrt(BAKS*BAUS).
- Happywhale 2022, 2nd place (Japanese slides)
  https://speakerdeck.com/rist/2nd-place-solution-happywhale-whale-and-dolphin-identification : a fixed cosine
  threshold of 0.5 on the retrieval score. `new_individual` is inserted at the rank where scores fall below the
  threshold, and the list is capped at 5 (example scores [0.7,0.3,0.2,0.1,0.05] with thr 0.4 give
  [id1, new, id2, id3, id4]). Test images with confidence >= 0.8 are pseudo-labelled, for 5 rounds. The 4th place used
  species-specific thresholds (public LB 0.82 -> 0.88 on some species). We could not read the 1st-place write-up. Its
  code repo https://github.com/knshnb/kaggle-happywhale-1st-place only shows `new_ratio` and `threshold` parameters in
  ensemble.py, and averages kNN and logit predictions.
- pyseter docs (https://philpatton.github.io/pyseter/negative.html): `insert_new_id` puts new_individual "at the
  threshold" (example 0.5), then pools duplicate ids and keeps the minimum distance.
- MAP@5 logic (our derivation): with p = P(query is new) and ranking by calibrated probability, put "new" where its
  probability exceeds the next candidate's identity probability. The expected gain of rank r is prob/r, so sort all
  candidates (identities + new) by probability and take the top 5. With ~136 new ids among 2,791 test images, p(new) is
  roughly 12-20% per species. That was our early estimate from the team's counts; the later EM estimates in the fusion
  part were about 0.33-0.40. Either way, "new" belongs in the top 5 for almost every low-confidence query, and at
  rank 1 only when the top identity's probability is below p(new).
- Use for us, in the fusion part: calibrate P(same id | score) with isotonic or logistic regression. Get P(new) as the
  product over identities of (1 - P_i), or from a logistic model on [top1 score, top1-top2 margin, species, viewpoint,
  test-test cluster size]. Fit it with held-out-identity simulation on train (leave-id-out), with per-species
  thresholds. Use the test-test graph: new individuals have images whose nearest neighbours are other test images
  rather than train images.
- Allowed? Yes: logistic regression, isotonic regression, clustering and simple threshold logic.

## 7. Retrieval tricks
- k-reciprocal re-ranking (Zhong et al., CVPR 2017, arXiv 1701.08398) https://arxiv.org/abs/1701.08398: it encodes
  the k-reciprocal neighbour set as a vector and uses the Jaccard distance between sets. The final distance is
  `(1-lambda)*d_Jaccard + lambda*d_original`. Defaults (memory, not verified): k1=20, k2=6, lambda=0.3. The gains were on
  Market-1501 and similar datasets (numbers not extracted here). It runs at test time without labels, so it can use
  the test-test structure.
- alpha-QE / DBA (memory, Radenovic et al. 2018): average the top-n neighbours weighted by max(cos,0)^alpha, with
  alpha~3, then query again. DBA does the same on the database side. It works well when classes have many images
  (leopard: up to 391 imgs/id). But 99 leopard ids have 1 image, and QE with n>1 can hurt singletons, so use a small
  n=2-3 and cap it with a similarity threshold.
- PCA whitening (memory): fit PCA on the train descriptors, whiten (divide by sqrt eigenvalue), L2-normalise, and
  optionally keep 256-512 dims. This often adds several points for ArcFace-type embeddings. LDA with identity as the
  class (within-class whitening) is the supervised variant, and shrinkage LDA handles classes with 1-2 images.
- Per-identity aggregation: compare max similarity, mean of the top r, and the prototype (class mean). The
  Spotted/AnimalCLEF26 papers use the mean of the top-r reference scores per identity with a margin check, and WR10k
  uses the nearest mean. For identities whose photos are very different from each other (different viewpoints), max
  or top-r mean is safer than the class mean.
- Viewpoint: restrict or penalise cross-viewpoint pairs. Left vs right never matches for SIFT, but the MiewID
  descriptor may still align them. Use viewpoint as a feature in the calibration model rather than as a hard filter,
  because the labels are sometimes missing.
- Use for us: the global descriptor part tests PCA whitening, LDA, QE and k-reciprocal re-ranking on the global
  cosine. The fusion part uses k-reciprocal neighbours on test-test pairs for clustering.
- Allowed? Yes, all of it is linear algebra and kNN.

## Top 10 ideas (expected gain / effort)
1. Global descriptor part, low effort, high gain: L2-normalise MiewID and use cosine kNN with per-identity top-r
   aggregation. Add a PCA-whitening or shrinkage-LDA projection fitted on train. This is the baseline plus a cheap
   boost.
2. Fusion part, medium effort, high gain: decide new_individual through a calibrated probability (isotonic or
   logistic on the top-1 score, margin and species) and insert it by probability ranking into the top 5. Tune per
   species with leave-ids-out simulation.
3. Fusion part, medium effort, high gain: cluster the test images (k-reciprocal + connected components, Louvain or
   agglomerative). Test images that form a cluster with no train anchor are new. Clusters attached to a train id share
   its label (vote pooling).
4. SIFT matching part, medium-high effort, medium-high gain: LNBNN one-vs-many SIFT voting with faiss and RootSIFT,
   restricted to the same species and viewpoint and to the top-B shortlist identities from MiewID.
5. SIFT matching part, medium effort, medium gain: partial-affine RANSAC inlier counts for the top ~20 candidate
   images. HotSpotter reports only a marginal gain, so this has lower priority than idea 4.
6. Fusion part, medium effort, medium-high gain: WildFusion-style fusion. Calibrate the cosine and SIFT scores
   separately with isotonic regression on same-vs-different pairs and average them (or use logistic regression on
   both). Ablate the weights.
7. Global descriptor part, low effort, low-medium gain: alpha query expansion or database-side augmentation, with a
   cautious n (2-3) and a similarity threshold.
8. Fusion part, medium effort, medium gain: pseudo-label self-training. Add confident test predictions (>=0.8) to the
   reference set and iterate for a few rounds (Happywhale 2nd place).
9. Global descriptor part, low effort, low-medium gain: check the last 104 dims of the 2,152-d vector (the 2,048 vs
   2,152 question) with an ablation. Train an sklearn MLP or logistic regression on the embeddings as a second ranker.
10. Fusion part, low effort, low gain: time- or similarity-aware CV. Cluster near-duplicates before splitting;
    [WR10k] shows that random splits overestimate by more than 10 points.

Sources: arXiv 2412.05602, 2406.09211, 2408.12934, 2608.02469, 2607.00804, 2508.17605, 1701.08398; Happywhale 2nd
place slides (speakerdeck link above); pyseter docs.
