"""Evaluate cached SIFT pair features on the V3 splits: SIFT alone and cos + w*log1p(feature).
Usage: python experiments/sift_eval.py [method] [feature ...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import NEW, NEW_SHARE_V3, SEEDS, V3, feats, make_split, map5, rank_with_new
from sift_match import norm

METHOD = sys.argv[1] if len(sys.argv) > 1 else "rsift"
FEATS = sys.argv[2:] or ["inliers", "inliers_sim", "mutual", "matches"]
W_GRID = (0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4)
T_COS = np.round(np.arange(0.30, 1.21, 0.02), 2)
T_SIFT = np.arange(0, 81, 1.0)
_cache = {}


def base(seed, sp):
    """Query df, identity names, cos per identity, shortlist pair df."""
    if (seed, sp) not in _cache:
        gal, qry = make_split(seed, **V3)
        g, q = gal[gal.species == sp], qry[qry.species == sp]
        names, gcode = np.unique(g.identity.to_numpy(), return_inverse=True)
        S = norm(feats(q)) @ norm(feats(g)).T
        C = pd.DataFrame(S.T).groupby(gcode).max().to_numpy().T
        z = np.load(f"results/B_{METHOD}_seed{seed}.npz")
        d = pd.DataFrame({k: z[k] for k in z.files})
        qpos = pd.Series(np.arange(len(q)), index=q.id)
        d = d[d.qid.isin(qpos.index)].reset_index(drop=True)
        assert d.qid.nunique() == len(q), "cache does not cover all queries of this split"
        d["qi"] = qpos[d.qid].values
        d["ii"] = pd.Series(gcode, index=g.id)[d.gid].values
        d["same"] = (q.label.to_numpy()[d.qi] == names[d.ii]).astype(int)
        _cache[seed, sp] = q, names, C, d
    return _cache[seed, sp]


def ident_matrix(d, shape, val, fill):
    M = np.full(shape, fill, float)
    a = pd.Series(np.asarray(val, float)).groupby([d.qi.values, d.ii.values]).max()
    M[a.index.get_level_values(0), a.index.get_level_values(1)] = a.values
    return M


def best(res, T):
    """(seeds x thresholds) -> threshold, mean, std at the best mean."""
    r = np.array(res)
    j = r.mean(0).argmax()
    return T[j], r.mean(0)[j], r[:, j].std()


def evaluate(feat):
    rows = []
    for sp in ("hyena", "leopard"):
        ns = NEW_SHARE_V3[sp]
        R = {"cos": [], "sift": [], **{w: [] for w in W_GRID}}
        CL = {k: [] for k in R}
        HARD = {k: [] for k in R}
        auc_pair, auc_pair_lo, auc_new = [], [], {"cos": [], "sift": [], "blend0.1": []}
        for seed in SEEDS:
            q, names, C, d = base(seed, sp)
            f = d[feat].values.astype(float)
            lab = q.label.to_numpy()
            known = lab != NEW
            hard = known & (C.max(1) < 0.8)
            auc_pair.append(roc_auc_score(d.same, f))
            lo = (d.cos < 0.8).to_numpy()
            auc_pair_lo.append(roc_auc_score(d.same[lo], f[lo]))
            Sf = ident_matrix(d, C.shape, f + 1e-3 * d.cos.values, -np.inf)
            Sf = np.where(np.isinf(Sf), -1 + 1e-3 * C, Sf)  # outside shortlist: below, ordered by cos
            cands = {"cos": (C, T_COS), "sift": (Sf, T_SIFT)}
            for w in W_GRID:
                cands[w] = (np.maximum(C, ident_matrix(d, C.shape, d.cos.values + w * np.log1p(f), -np.inf)), T_COS)
            for k, (M, T) in cands.items():
                R[k].append([map5(rank_with_new(M, names, t), lab, ns) for t in T])
                CL[k].append(map5(rank_with_new(M[known], names, -np.inf), lab[known]))
                HARD[k].append(map5(rank_with_new(M[hard], names, -np.inf), lab[hard]))
            for k, M in (("cos", C), ("sift", Sf), ("blend0.1", cands[0.1][0])):
                auc_new[k].append(roc_auc_score(known, M.max(1)))
        for k in R:
            t, m, s = best(R[k], T_SIFT if k == "sift" else T_COS)
            rows.append(dict(species=sp, feat=feat, method=k if isinstance(k, str) else f"blend w={k}",
                             t_new=t, map5=m, std=s, closed=np.mean(CL[k]), closed_hard=np.mean(HARD[k])))
        print(f"{sp} [{feat}]: pair AUC {np.mean(auc_pair):.3f} (cos<0.8 pairs {np.mean(auc_pair_lo):.3f}) | "
              "NEW-detection AUC: " + ", ".join(f"{k} {np.mean(v):.3f}" for k, v in auc_new.items()), flush=True)
    return pd.DataFrame(rows)


def shortlist_recall():
    for sp in ("hyena", "leopard"):
        r, sz, hard = [], [], []
        for seed in SEEDS:
            q, names, C, d = base(seed, sp)
            known = q.label.to_numpy() != NEW
            hit = d.groupby("qi").same.max().reindex(range(len(q)), fill_value=0).to_numpy()
            r.append(hit[known].mean())
            hard.append(hit[known & (C.max(1) < 0.8)].mean())
            sz.append(d.groupby("qi").size().mean())
        print(f"{sp}: shortlist recall (known queries) {np.mean(r):.4f} ± {np.std(r):.4f}, "
              f"hard (cos<0.8) {np.mean(hard):.4f}, mean size {np.mean(sz):.0f} images")


if __name__ == "__main__":
    shortlist_recall()
    df = pd.concat([evaluate(f) for f in FEATS])
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    df.to_csv(f"results/B_{METHOD}_eval_v3.tsv", sep="\t", index=False)
