# Kaggle submissions

Each Kaggle submission has a notebook in `notebooks/` and a git tag. The notebook rebuilds the submitted CSV and checks that every prediction matches.

We made submissions 1 to 3 on 2026-11-19, before this repository existed. We added their notebooks and tags later. The tag message gives the original submission time.

| Tag | Kaggle ref | Submitted (UTC) | Notebook | CSV | Validation MAP@5 (hyena / leopard) | Public score |
|---|---|---|---|---|---|---|
| `sub01` | 58559966 | 2026-11-19 12:36 | `notebooks/sub01_baseline.ipynb` | `submissions/sub01_baseline.csv` | 0.827 / 0.764 | 0.74315 |
| `sub02` | 58559983 | 2026-11-19 12:37 | `notebooks/sub02_fusion.ipynb` | `submissions/D_fusion_npz-A_best_miewid.csv` | 0.882 / 0.826 | 0.81146 |
| `sub03` | 58562306 | 2026-11-19 13:40 | `notebooks/sub03_fusion_sift.ipynb` | `submissions/D2_npz-A_best_pairs-B_rsift-mutual_pairs-B_rsift-inliers.csv` | 0.886 / 0.860 | 0.84140 |
| `sub04` | 58733315 | 2026-11-22 17:20 | `notebooks/sub04_probe_all_new.ipynb` | `submissions/sub04_probe_all_new.csv` | probe, not a model | 0.31113 |
| `sub05` | 58736451 | 2026-11-22 18:38 | `notebooks/sub05_stack.ipynb` | `submissions/sub05_stack.csv` | 0.890 / 0.866 | 0.85468 |
| `sub06` | 58810601 | 2026-11-24 04:17 | `notebooks/sub06_sift_wide.ipynb` | `submissions/sub06_sift_wide.csv` | 0.890 / 0.870 | 0.85504 |
| `sub06b` | 58844192 | 2026-11-24 18:05 | `notebooks/sub06b_round2.ipynb` | `submissions/final_submission.csv` | 0.893 / 0.871 | 0.85623 |
| `sub07` | 58929007 | 2026-11-26 05:36 | `notebooks/sub07_stack.ipynb` | `submissions/sub07_stack.csv` | 0.898 / 0.876 | 0.86955 |
| `sub08` | 58959281 | 2026-11-26 17:40 | `notebooks/sub08_lnbnn.ipynb` | `submissions/sub08_lnbnn.csv` | 0.898 / 0.878 | 0.87154 |
| `sub09` | 58996175 | 2026-11-27 10:28 | `notebooks/sub09_lnbnn2_blend.ipynb` | `submissions/sub09_lnbnn2_blend.csv` | 0.899 / 0.882 | 0.87485 |

`sub04` gives every image the single guess `new_individual`, so its score is the share of new animals in the public test images.

Final standings: `sub09` scored **0.89656** on the private leaderboard (about 70% of the test set), rank 5. Over the whole test set that is about 0.3 x 0.87485 + 0.7 x 0.89656 = 0.890, against 0.889 on validation. On Kaggle we selected sub07, sub08 and sub09 for the final leaderboard.
