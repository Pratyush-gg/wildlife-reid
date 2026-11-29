# Wildlife re-identification of hyenas and leopards

This is our code for the Kaggle competition `projectwild3`. Each test image shows a spotted hyena or a leopard. For every test image we give up to 5 guesses: a known animal from the training set, or `new_individual` if we think the animal was never seen before. Kaggle scores this with MAP@5.

We only get features, not images. Each image has a 2,152-number MiewID vector and up to 500 SIFT keypoints. The rules allow classical ML only.

## Team (group 3)

| Member | Work | Notebook |
|---|---|---|
| Pratyush Kumar (2024433), representative | data checks, validation setup, baseline | `sub01_baseline.ipynb` |
| Ayan Ahmed (2024143) | MiewID whitening (PCA, LDA, WCCN), score fusion and the `new_individual` decision | `sub02_fusion.ipynb` |
| Tejas Singh Bidhuri (2024590) | SIFT matching, error analysis, figures | `sub03_fusion_sift.ipynb` |

## Model versions

| Version | What it does | Validation MAP@5 (hyena / leopard) | Public score |
|---|---|---|---|
| v1 (sub01) | Cosine similarity of MiewID vectors. A fixed threshold per species decides `new_individual`. | 0.827 / 0.764 | 0.74315 |
| v2 (sub02) | PCA-whitened MiewID plus test-to-test features, combined by logistic regression. Known animals and `new_individual` are ranked by probability. | 0.882 / 0.826 | 0.81146 |
| v3 (sub03) | WCCN-whitened MiewID plus SIFT match counts, combined the same way. | 0.886 / 0.860 | 0.84140 |
| v4 (sub05) | v3 plus a per-animal logistic regression classifier, cosine to each animal's mean vector, 30 candidates, and the new-animal share measured by the `sub04` probe. | 0.890 / 0.866 | 0.85468 |
| v5 (sub06) | v4 with SIFT on the 20 best photos of each of the top 30 leopard candidates. | 0.890 / 0.870 | 0.85504 |
| v6 (sub06b) | v5 plus query-neighbourhood features built from identity-cross-fitted logistic predictions (Ayan). | 0.893 / 0.871 | 0.85623 |
| v7 (sub07)| v5 plus k-reciprocal re-ranking against gallery encounters, the spread of SIFT inliers, out-of-fold round-2 neighbour features, and the average of logistic regression and gradient boosting. | 0.898 / 0.876 | 0.86955 |
| v8 (sub08) | v7 plus whole-gallery LNBNN for leopards: up to 10 animals with the most LNBNN votes that WCCN's top 30 missed are added as candidates, and the LNBNN score is a feature. | 0.898 / 0.878 | 0.87154 |
| **v9 (sub09, final)** | v8 with LNBNN searching only the gallery and extra leopard candidates chosen by their best photo, plus within-query relative features and LightGBM added to the logistic regression + gradient boosting average. | **0.899 / 0.882** | 0.87485 (private 0.89656, rank 5) |

`SUBMISSIONS.md` lists every Kaggle submission with its git tag and notebook.

## Setup

1. Install the libraries: `pip install -r requirements.txt` (Python 3.13).
2. Download the competition files into `data/`, so that the csv files are in `data/reid_student_data_main/`. Kaggle unzips the two SIFT `.npz` files into folders of `.npy` files. Run `python prepare_data.py` to zip them back into `sift_features_train.npz` and `sift_features_test.npz`.
3. Open a notebook from `notebooks/` and run it. It rebuilds its submission CSV and checks that the result matches the file in `submissions/`.

The original full run took 91 minutes on our 12-core, 16 GB laptop: about 20 minutes for WCCN and 64 minutes for SIFT matching (3.58 million image pairs). `python run_all.py` rebuilds the final submission, sub09 (`submissions/sub09_lnbnn2_blend.csv`), and writes a validated copy to `outputs/final_submission.csv`. SIFT matching uses multiple processes, so it runs faster with more free memory. The results are cached in `results/`, so later runs take a few minutes.

## How we validate

We split the training set by species, with 5 random seeds. 20% of the animals are held out completely, so their images act as new animals. Photos of the same animal that are almost identical (MiewID cosine above 0.85) stay on the same side of the split, so near-copies don't inflate the score. MAP@5 is weighted so that new animals make up 33% of the score, which is our estimate for the test set.

## Folders

```
final_report.ipynb  the final report: rebuilds the three selected models (v1, v3, v9) and analyses them
src/            the pipeline, including everything the final submission (sub09) runs
experiments/    experiment scripts (what we tried, kept as a record)
notebooks/      one notebook per Kaggle submission
submissions/    the submitted CSV files
run_all.py      runs the whole pipeline
prepare_data.py repacks the SIFT files after download
```

Run every script from the repository root, for example `python src/fusion.py`.

| `src/` file | Purpose |
|---|---|
| `common.py` | data loading, validation splits, MAP@5, submission checks |
| `eda.py` | data checks and statistics |
| `baseline.py` | cosine baseline |
| `global_lib.py`, `global_best.py` | MiewID whitening (PCA, LDA, WCCN) |
| `sift_match.py`, `sift_run.py` | SIFT matching with ratio test and RANSAC |
| `fusion.py`, `fusion_prior.py` | logistic regression fusion and the `new_individual` share |
| `fusion_repro_sub02.py` | rebuilds submission 2 |
| `error_analysis.py` | where the model loses points |
| `sift_wide.py` | SIFT on the 20 best photos of each of the top 30 leopard candidates (from sub06) |
| `sift_spread.py` | spread of SIFT inliers for borderline pairs (from sub07) |
| `encounter_sources.py` | k-reciprocal re-ranking against gallery encounters (from sub07) |
| `final_stack.py`, `final_stack_submission.py` | round 2 and the LR + gradient boosting stack (sub07) |
| `lnbnn.py` | whole-gallery LNBNN votes and the leopard candidate rescue (sub08, sub09) |
| `blend.py` | within-query relative features and LightGBM in the model average (sub09) |
| `submission.py` | validation and test predictions of sub08 and sub09, the final submission |

| `experiments/` file | What we tested |
|---|---|
| `global_exp.py` | all whitening methods and settings |
| `animal_classifier.py` | per-animal WCCN classifiers evaluated as fusion sources |
| `sift_tune.py`, `sift_tune_eval.py` | ratio test and RANSAC settings |
| `sift_eval.py` | SIFT alone and in a simple blend |
| `sift_lnbnn.py` | one-vs-many SIFT scoring for hyenas (not used) |
| `self_train.py`, `self_train_submission.py` | cross-fitted round-two query features and submission |
| `stack_revive.py`, `fusion_tune.py`, `xgb_check.py` | rejected features inside the stack; LightGBM, CatBoost, XGBoost and blends |
| `gemini4.py`, `gemini6.py`, `gemini6b.py` | XQDA, VLAD, spatial SIFT, metric learning, label propagation, LNBNN candidates |
| `new_decision.py`, `tail_check.py` | the known-vs-new decision and its confident errors |
| `lnbnn_check.py`, `lnbnn2_check.py`, `lnbnn2_variants.py`, `lnbnn2_variants2.py`, `sub09_blend_check.py` | the LNBNN search review, rescue variants and the blend behind sub09 |
