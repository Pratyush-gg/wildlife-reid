# Global descriptor part: MiewID similarity and WCCN whitening

Code: `global_lib.py` (transforms, aggregation, evaluation), `global_exp.py` (experiment groups, raw rows in
`results/A_exp.tsv`) and `global_best.py`, which writes `results/A_best_<split>.npz` for the fusion part.

## Protocol
The protocol is the same as in `baseline.py`. Each species is evaluated on seeds 0-4 of the standard V2 split
(`make_split(seed, **V2)`, encounter-aware). MAP@5 is weighted to the estimated test share of new individuals
(`TEST_NEW_SHARE`: hyena 0.30, leopard 0.50). We choose one `new_individual` threshold per species on the seed mean.
The threshold grid is 101 quantiles of the pooled top-1 identity scores, because the methods have different score
scales.

We report mean ± std over seeds and two extra columns. `closed` is closed-set MAP@5 on known queries only (no NEW).
`hard` is closed-set MAP@5 on known queries whose best raw cosine to their own identity is below 0.7, so the gallery
holds no near-duplicate of them. Everything learned (means, PCA, LDA, metrics) is fitted only on the gallery of each
split, and for test on all of train. The final method was re-scored on V3 with NEW_SHARE_V3
(`A_SPLIT=V3 python src/global_best.py`). Threads were capped at 2.

## Methods
- L2 cosine (baseline). Scale each descriptor to length 1 and compare by dot product (cosine). An identity's score is
  its best-matching gallery image (max).
- Centring. Subtract the gallery mean before L2. All MiewID vectors share a large common component (mean value 0.55),
  and all images look alike in that direction. Removing it makes the cosine depend on what differs between animals.
  The transductive variant uses the mean of gallery + queries (unlabelled, so allowed).
- Signed square root (power normalisation). Apply x -> sign(x)|x|^a before centring and L2. This damps a few very
  large "bursty" coordinates, so one strong dimension cannot dominate the cosine.
- PCA whitening. Centre, rotate onto the principal axes of the gallery, keep the top d axes, divide each axis by
  sqrt(eigenvalue + eps * mean eigenvalue), then L2. Plain cosine is dominated by the few high-variance directions,
  where pose, background and lighting often sit. Whitening gives every direction equal weight, so identity
  information in low-variance directions counts too. eps stops the noisiest tiny-variance axes from being blown up
  (regularised whitening). eps=0 is full whitening and does worse. This is unsupervised and fitted on gallery images.
- LDA projection. This one is supervised. It finds directions w that maximise between-identity variance relative to
  within-identity variance (the generalised eigenproblem Sb w = lambda Sw w), using the gallery labels. Images are
  then compared by cosine in the (#identities - 1)-dim LDA space. With 2,152 dims and few images per animal, Sw is
  singular, so we shrink it towards a scaled identity: `(1-s) Sw + s * tr(Sw)/D * I`, with s from Ledoit-Wolf or fixed.
  A large s is close to plain PCA on class means, and a small s is full within-class whitening. The projected axes are
  whitened within class, which suppresses the variation between photos of the same animal.
- Pooled-species LDA. The same, but fitted on the hyena and leopard galleries together (each centred on its own mean),
  so more identities inform the projection.
- WCCN (within-class covariance normalisation), the method we kept. It is a learned Mahalanobis metric with a linear
  projection. Apply signed sqrt, centre and L2, reduce with PCA to d = 1024 dims, then multiply by Sw^(-1/2) and
  compare by cosine. Here Sw is the within-identity covariance of the gallery (each image minus its identity mean)
  plus `lam * mean(diag Sw) * I`, with lam = 0.3. Directions in which photos of the same animal vary a lot (pose, light,
  crop) are shrunk. Directions in which an animal's photos agree are kept and amplified. LDA keeps only the
  #identities - 1 directions that separate the gallery identities, but WCCN throws no dimension away. That matters
  because a third of the test animals are new, and the gallery identities' between-class directions do not represent
  them. lam regularises Sw, since many identities have only 1-2 images.
- Identity aggregation. Turn image scores into an identity score by max (best image), mean, mean of the best 2,
  prototype (cosine to the L2-normalised mean embedding of the identity), or `a*max + (1-a)*prototype`.
- Viewpoint. Flank is L for left/frontleft/backleft, R for the matching right views, and none otherwise or when
  missing. We subtract lam from the scores of query/gallery pairs with opposite flanks (lam=2 means exclude).
  Missing, front and back are never penalised.
- alpha-query expansion. Replace the query by L2(query + sum of its top-k gallery neighbours weighted by sim^alpha)
  and search again. When the neighbours are right, this averages away noise specific to the query.
- Label-aware database augmentation (DBA). Each gallery image is replaced by a weighted mean of itself and its
  nearest gallery images of the same identity (the labels are known). This smooths the gallery.
- k-reciprocal re-ranking (Zhong et al. 2017). Transductive and label-free. On gallery + queries together, two images
  are related if each is in the other's k1 nearest neighbours. Images are compared by the Jaccard distance of their
  expanded, weighted k-reciprocal sets, mixed with the original distance (weight lam).

## Results on V2 (weighted with TEST_NEW_SHARE, mean ± std over 5 seeds; full list in `results/A_exp.tsv`)
| method | hyena val MAP@5 | leopard val MAP@5 | closed-set hy / leo | hard closed hy / leo |
|---|---|---|---|---|
| L2 cosine, max (baseline, V2-tuned) | 0.830 ± 0.006 | 0.831 ± 0.021 | 0.834 / 0.839 | 0.761 / 0.736 |
| centre(gallery) + L2 | 0.827 ± 0.010 | 0.842 ± 0.022 | 0.837 / 0.846 | 0.766 / 0.744 |
| centre(gallery+query) + L2 | 0.829 ± 0.009 | 0.845 ± 0.022 | 0.838 / 0.846 | 0.767 / 0.743 |
| signed sqrt + centre + L2 | 0.831 ± 0.009 | 0.851 ± 0.020 | 0.843 / 0.844 | 0.773 / 0.747 |
| PCA512 (no whitening) | 0.827 ± 0.008 | 0.842 ± 0.023 | 0.835 / 0.845 | 0.763 / 0.736 |
| PCA-whiten 128, eps 0 | 0.822 ± 0.011 | 0.839 ± 0.025 | 0.834 / 0.832 | 0.760 / 0.715 |
| PCA-whiten 512, eps 0 | 0.843 ± 0.013 | 0.852 ± 0.025 | 0.853 / 0.847 | 0.789 / 0.737 |
| PCA-whiten 1024, eps 1 | 0.850 ± 0.011 | 0.853 ± 0.023 | 0.865 / 0.851 | 0.806 / 0.753 |
| PCA-whiten 1500, eps 3 | 0.851 ± 0.009 | 0.852 ± 0.024 | 0.867 / 0.851 | 0.809 / 0.754 |
| sqrt -> PCA-whiten 1024, eps 1 | 0.848 ± 0.012 | 0.861 ± 0.021 | 0.862 / 0.849 | 0.802 / 0.752 |
| LDA, Ledoit-Wolf shrink (sqrt) | 0.851 ± 0.009 | 0.857 ± 0.013 | 0.869 / 0.853 | 0.811 / 0.736 |
| LDA shrink 0.6 (sqrt) | 0.851 ± 0.010 | 0.865 ± 0.015 | 0.874 / 0.862 | 0.818 / 0.770 |
| LDA, pooled species (sqrt) | 0.846 ± 0.011 | 0.858 ± 0.013 | 0.864 / 0.855 | 0.803 / 0.747 |
| **WCCN d1024 lam0.3 (sqrt)** | **0.858 ± 0.010** | **0.871 ± 0.018** | 0.879 / 0.859 | 0.827 / 0.771 |
| WCCN d1024 lam1.0 (sqrt) | 0.856 ± 0.008 | 0.869 ± 0.019 | 0.879 / 0.857 | 0.826 / 0.770 |
| WCCN d1500 lam0.3 (sqrt) | 0.856 ± 0.010 | 0.871 ± 0.019 | 0.877 / 0.862 | 0.823 / 0.775 |
| WCCN d1024 lam0.3 (L2+centre, no sqrt) | 0.862 ± 0.011 | 0.865 ± 0.019 | 0.890 / 0.861 | 0.842 / 0.771 |
| *on WCCN:* agg top-2 mean | 0.856 ± 0.010 | 0.878 ± 0.018 | 0.882 / 0.869 | 0.831 / 0.774 |
| *on WCCN:* agg mean | 0.831 ± 0.013 | 0.698 ± 0.018 | 0.861 / 0.631 | 0.802 / 0.477 |
| *on WCCN:* agg prototype | 0.851 ± 0.011 | 0.845 ± 0.013 | 0.875 / 0.859 | 0.819 / 0.742 |
| *on WCCN:* 0.5 max + 0.5 prototype | 0.857 ± 0.009 | 0.878 ± 0.015 | 0.882 / 0.873 | 0.829 / 0.776 |
| *on WCCN:* opposite-flank penalty 0.05 | 0.856 ± 0.009 | 0.873 ± 0.018 | 0.872 / 0.858 | 0.816 / 0.764 |
| *on WCCN:* opposite-flank exclusion | 0.852 ± 0.009 | 0.874 ± 0.017 | 0.862 / 0.857 | 0.802 / 0.756 |
| *on WCCN:* alpha-QE k1 a1 | 0.859 ± 0.008 | 0.872 ± 0.015 | 0.878 / 0.857 | 0.825 / 0.770 |
| *on WCCN:* label-DBA 2 | 0.858 ± 0.011 | 0.872 ± 0.017 | 0.880 / 0.861 | 0.827 / 0.774 |
| *on WCCN:* k-reciprocal k1=20 k2=6 | 0.858 ± 0.009 | 0.859 ± 0.013 | 0.874 / 0.857 | 0.819 / 0.757 |
| *on WCCN:* k-reciprocal k1=6 k2=2 | 0.867 ± 0.007 | 0.860 ± 0.013 | 0.879 / 0.849 | 0.825 / 0.752 |

Re-scored on V3 (V3 split, NEW_SHARE_V3 0.33/0.33):
| method | hyena | leopard | closed hy / leo |
|---|---|---|---|
| L2 cosine baseline (V3-tuned) | 0.834 ± 0.006 | 0.797 ± 0.015 | 0.832 / 0.795 |
| PCA-whiten 1024 eps 1 | 0.856 ± 0.008 | 0.811 ± 0.017 | 0.863 / 0.805 |
| LDA shrink 0.6 (sqrt) | 0.856 ± 0.007 | 0.817 ± 0.013 | 0.874 / 0.820 |
| **WCCN d1024 lam0.3 (sqrt)** | **0.864 ± 0.007** | **0.820 ± 0.016** | 0.879 / 0.821 |

## Conclusions
- We kept signed sqrt + centre + PCA1024 + regularised within-identity whitening (WCCN), with max aggregation. It
  gains +0.028 / +0.040 (hyena / leopard) over the re-tuned baseline on V2 and +0.030 / +0.023 on V3. The gains hold on the
  hard queries with no near-duplicate (+0.066 / +0.035), so they do not come from near-duplicate frames. The result
  is stable for d from 512 to 1500 and lam from 0.1 to 1.
- Whitening helps only when it is regularised (eps or lam). Unregularised or low-dimensional (128) whitening hurts.
- LDA is good but slightly below WCCN, because it keeps only #ids-1 directions. Pooling the species in LDA hurts a
  little.
- Several ideas were flat (within about 1 std) and were dropped. Viewpoint penalties gave nothing: MiewID already
  scores opposite flanks low, and hard exclusion hurts hyenas. alpha-QE and DBA were flat. k-reciprocal re-ranking
  with small k helps hyena open-set by +0.009 but costs leopard -0.011. Top-2 and max+prototype aggregation give
  +0.007 for leopard and -0.002 for hyena. Mean aggregation is very bad for leopards, whose big identities contain
  many different-looking photos.
- Output files: `results/A_best_<split>.npz` (frozen). They hold WCCN image-level cosines for the V2 seed splits, with
  string ids. For V3, select the queries by qid. For test, the gallery is all of train, everything is fitted on train
  only, and no test features are used.
