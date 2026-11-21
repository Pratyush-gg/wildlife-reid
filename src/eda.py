"""Check the data against the spec and print key stats."""
import numpy as np
import pandas as pd

D = "data/reid_student_data_main/"
tr, te = pd.read_csv(D + "train.csv"), pd.read_csv(D + "test.csv")
X = np.load(D + "miewid_features.npy")
ids = pd.read_csv(D + "miewid_ids.csv")
sub = pd.read_csv(D + "sample_submission.csv")

assert len(tr) == 7163 and len(te) == 2791, (len(tr), len(te))
assert X.shape == (9954, 2152) and X.dtype == np.float32, (X.shape, X.dtype)
assert len(ids) == 9954 and set(ids.iloc[:, 0]) == set(tr.id) | set(te.id)
assert set(sub.id) == set(te.id)
print("spec checks OK | miewid_ids columns:", list(ids.columns))
print("NaN/inf in features:", (~np.isfinite(X)).sum(), "| row norms min/mean/max:",
      np.linalg.norm(X, axis=1).min().round(3), np.linalg.norm(X, axis=1).mean().round(3),
      np.linalg.norm(X, axis=1).max().round(3))

print("\ntrain species:\n", tr.species.value_counts().to_string())
print("test species:\n", te.species.value_counts().to_string())
print("\nviewpoint (train):\n", tr.viewpoint.value_counts(dropna=False).to_string())
print("viewpoint (test):\n", te.viewpoint.value_counts(dropna=False).to_string())

for sp, g in tr.groupby("species"):
    c = g.identity.value_counts()
    print(f"\n{sp}: {c.size} identities, imgs/id min {c.min()} median {c.median()} max {c.max()}")
    print("  ids with 1 img:", (c == 1).sum(), "| 2 imgs:", (c == 2).sum(), "| >=10:", (c >= 10).sum())

for split, df in [("train", tr), ("test", te)]:
    z = np.load(D + f"sift_features_{split}.npz")
    n = np.array([z[f"{i}_xy"].shape[0] for i in df.id])
    d0 = z[f"{df.id.iloc[0]}_desc"]
    print(f"\nSIFT {split}: desc dtype {d0.dtype} shape {d0.shape} | kp count "
          f"0: {(n == 0).sum()}, <50: {(n < 50).mean():.1%}, <500: {(n < 500).mean():.1%}, median {np.median(n)}")

# nearest same-species train cosine per test image: how many look new
Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
row = {i: k for k, i in enumerate(ids.iloc[:, 0])}
for sp in ["hyena", "leopard"]:
    a = Xn[[row[i] for i in tr.id[tr.species == sp]]]
    b = Xn[[row[i] for i in te.id[te.species == sp]]]
    s = (b @ a.T).max(1)
    print(f"\n{sp} test->train max cosine sim percentiles 5/25/50/75/95:",
          np.percentile(s, [5, 25, 50, 75, 95]).round(3))
