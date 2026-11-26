"""Shared data loading, validation splits, ranking, MAP@5 and submission writing."""
from functools import lru_cache
from pathlib import Path
from zipfile import is_zipfile

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "data" / "reid_student_data_main"
(D.parents[1] / "results").mkdir(exist_ok=True)
NEW = "new_individual"
SEEDS = (0, 1, 2, 3, 4)


@lru_cache(maxsize=None)
def load():
    tr = pd.read_csv(D / "train.csv")
    te = pd.read_csv(D / "test.csv")
    X = np.load(D / "miewid_features.npy")
    row = pd.Series(np.arange(len(X)), index=pd.read_csv(D / "miewid_ids.csv").id)
    return tr, te, X, row


def feats(df):
    _, _, X, row = load()
    return X[row[df.id].to_numpy()]


@lru_cache(maxsize=2)
def _npz(split):
    path = D / f"sift_features_{split}.npz"
    if path.is_file() and is_zipfile(path):
        return np.load(path)
    unpacked = D.parent / f"sift_features_{split}.npz"
    if unpacked.is_dir():
        return unpacked
    raise FileNotFoundError(f"missing valid SIFT archive or extracted folder for {split}: {path}")


def sift(i):
    """(xy float32 n×2, desc uint8 n×128) for image id i; n may be 0."""
    z = _npz("train" if i.startswith("tr_") else "test")
    if isinstance(z, Path):
        return np.load(z / f"{i}_xy.npy"), np.load(z / f"{i}_desc.npy")
    return z[f"{i}_xy"], z[f"{i}_desc"]


def make_split(seed, new_frac=0.2, query_frac=0.25, encounter_c=None, query_cap=None):
    gal, qry = _make_split(seed, new_frac, query_frac, encounter_c)
    if query_cap:  # at most query_cap[species] queries per identity
        keep = []
        for sp, q in qry.groupby("species", sort=False):
            u = np.random.default_rng(seed).random(len(q))
            keep.append(q[pd.Series(u, index=q.index).groupby(q.identity).rank(method="first") <= query_cap[sp]])
        qry = pd.concat(keep).sort_index().reset_index(drop=True)
    return gal, qry


def _make_split(seed, new_frac, query_frac, encounter_c):
    """Per species: hold out new_frac of identities as NEW queries, send other encounters to queries with prob query_frac."""
    tr = load()[0]
    rng = np.random.default_rng(seed)
    gal, qry = [], []
    for _, g in tr.groupby("species"):
        ids = g.identity.unique()
        new_ids = rng.choice(ids, round(new_frac * len(ids)), replace=False)
        is_new = g.identity.isin(new_ids)
        qry.append(g[is_new].assign(label=NEW))
        k = g[~is_new].copy()
        k["enc"] = _encounters(k, encounter_c)
        u = pd.Series(rng.random(k.enc.nunique()), index=k.enc.unique())
        k["u"] = k.enc.map(u)
        keep = k.u == k.groupby("identity").u.transform("max")  # one guaranteed gallery encounter
        q = (k.u < query_frac) & ~keep
        gal.append(k[~q].drop(columns=["u", "enc"]))
        qry.append(k[q].drop(columns=["u", "enc"]).assign(label=lambda d: d.identity))
    return pd.concat(gal, ignore_index=True), pd.concat(qry, ignore_index=True)


def _encounters(df, c):
    """Encounter id per row: connected components of same-identity images with cosine > c."""
    if c is None:
        return df.id.to_numpy()
    from scipy.sparse.csgraph import connected_components
    F = feats(df)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    enc = np.empty(len(df), dtype=object)
    for ident, idx in df.groupby("identity").indices.items():
        _, lab = connected_components(F[idx] @ F[idx].T > c, directed=False)
        enc[idx] = [f"{ident}_{l}" for l in lab]
    return enc


# c=0.85 makes the share of val queries with top-1 cosine > 0.8 match the test set
V2 = dict(encounter_c=0.85)
# caps make val queries repeat each other as often as test images do
V3 = dict(encounter_c=0.85, query_cap={"hyena": 12, "leopard": 16})

# estimated share of new individuals in test (V2 / V3 estimates)
TEST_NEW_SHARE = {"hyena": 0.30, "leopard": 0.50}
NEW_SHARE_V3 = {"hyena": 0.33, "leopard": 0.33}


def per_identity(S, identities, agg="max"):
    """Collapse a (queries × gallery images) score matrix to (queries × identities)."""
    out = pd.DataFrame(S.T).groupby(np.asarray(identities)).agg(agg)
    return out.to_numpy().T, out.index.to_numpy()


def rank_with_new(S, names, t_new, k=5):
    """Top-k labels per row; NEW competes with score t_new (scalar or per row)."""
    S = np.hstack([S, np.broadcast_to(np.asarray(t_new, float).reshape(-1, 1), (len(S), 1))])
    names = np.append(names, NEW)
    top = np.argsort(-S, axis=1, kind="stable")[:, :k]
    return [list(names[r]) for r in top]


def map5(preds, truth, new_share=None):
    """MAP@5; new_share reweights NEW queries to that share of the score."""
    truth = list(truth)
    if len(preds) != len(truth):
        raise ValueError(f"{len(preds)} predictions vs {len(truth)} labels")
    sc = np.array([1 / (list(p)[:5].index(t) + 1) if t in list(p)[:5] else 0.0 for p, t in zip(preds, truth)])
    if new_share is None:
        return sc.mean()
    is_new = np.array([t == NEW for t in truth])
    return new_share * sc[is_new].mean() + (1 - new_share) * sc[~is_new].mean()


def write_submission(preds_by_id, path):
    """Validate {test id: [labels]} against the spec, then write the CSV."""
    tr, te, _, _ = load()
    valid = {sp: set(g.identity) | {NEW} for sp, g in tr.groupby("species")}
    if set(preds_by_id) != set(te.id):
        raise ValueError("must cover exactly the test ids")
    for i, sp in zip(te.id, te.species):
        p = preds_by_id[i]
        if not (1 <= len(p) <= 5 and len(set(p)) == len(p) and set(p) <= valid[sp]):
            raise ValueError(f"bad prediction {i} ({sp}): {p}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": te.id, "predictions": [" ".join(preds_by_id[i]) for i in te.id]}).to_csv(path, index=False)
    print("wrote", path)


def compare_submissions(new, submitted):
    """Compare predictions row by row; bytes can differ only in line endings."""
    a = pd.read_csv(new).set_index("id").predictions
    b = pd.read_csv(submitted).set_index("id").predictions.loc[a.index]
    same, first = (a == b).mean(), (a.str.split().str[0] == b.str.split().str[0]).mean()
    print(f"rows identical to the submitted file: {same:.2%} | same first guess: {first:.2%}")
    return same == 1


if __name__ == "__main__":
    # spec's worked example
    m = map5([["LEO0317", "LEO0102"], ["HYE0007", "HYE0042", NEW], ["LEO0102", "LEO0009", NEW], [NEW, "HYE0198"]],
             ["LEO0317", "HYE0042", NEW, "HYE0011"])
    assert abs(m - (1 + 0.5 + 1 / 3) / 4) < 1e-9, m
    assert map5([[NEW], ["a"]], [NEW, "b"], new_share=0.3) == 0.3
    try:
        map5([["a"]] * 3, ["a"])
        raise AssertionError("length mismatch must raise")
    except ValueError:
        pass

    assert rank_with_new(np.array([[0.9, 0.1, 0.5]]), np.array(["a", "b", "c"]), 0.3)[0] == ["a", "c", NEW, "b"]

    s, n = per_identity(np.array([[1.0, 3.0, 2.0]]), ["x", "y", "x"])
    assert list(n) == ["x", "y"] and s.tolist() == [[2.0, 3.0]]

    tr = load()[0]
    for seed in SEEDS:
        g, q = make_split(seed, **V2)
        assert len(g) + len(q) == len(tr) and not set(g.id) & set(q.id)
        known = q[q.label != NEW]
        assert set(known.label) <= set(g.identity)
        assert not set(q[q.label == NEW].identity) & set(g.identity)
        for sp in ("hyena", "leopard"):
            qs = q[q.species == sp]
            print(f"seed {seed} {sp}: gallery {len(g[g.species == sp])}, queries {len(qs)}, "
                  f"new {(qs.label == NEW).mean():.0%}")

    xy, desc = sift(tr.id.iloc[0])
    assert xy.shape[1] == 2 and desc.shape[1] == 128 and desc.dtype == np.uint8
    print("common.py self-checks OK")
