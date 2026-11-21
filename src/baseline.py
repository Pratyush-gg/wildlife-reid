"""Baseline: max MiewID cosine per identity, NEW as a pseudo-identity with a per-species threshold."""
import numpy as np

from common import NEW, SEEDS, TEST_NEW_SHARE, V2, feats, load, make_split, map5, per_identity, rank_with_new, write_submission

T_GRID = np.round(np.arange(0.30, 0.81, 0.02), 2)


def norm(A):
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def scores(gal, qry):
    return per_identity(norm(feats(qry)) @ norm(feats(gal)).T, gal.identity)


# threshold search on validation, averaged over seeds
res = {sp: np.zeros((len(SEEDS), len(T_GRID))) for sp in ("hyena", "leopard")}
closed = {sp: [] for sp in res}  # closed-set MAP@5 on known queries only
for si, seed in enumerate(SEEDS):
    gal, qry = make_split(seed, **V2)
    for sp in res:
        g, q = gal[gal.species == sp], qry[qry.species == sp]
        S, names = scores(g, q)
        for ti, t in enumerate(T_GRID):
            res[sp][si, ti] = map5(rank_with_new(S, names, t), q.label, TEST_NEW_SHARE[sp])
        known = (q.label != NEW).to_numpy()
        closed[sp].append(map5(rank_with_new(S[known], names, -np.inf), q.label[known]))

best_t = {}
for sp, r in res.items():
    m = r.mean(0)
    j = m.argmax()
    best_t[sp] = T_GRID[j]
    print(f"{sp}: best t_new={T_GRID[j]}  val MAP@5 {m[j]:.4f} ± {r[:, j].std():.4f}  "
          f"| known-only closed-set MAP@5 {np.mean(closed[sp]):.4f}")
    print("   t:   ", " ".join(f"{t:.2f}" for t in T_GRID[::3]))
    print("   map: ", " ".join(f"{v:.3f}" for v in m[::3]))

# test: gallery = all of train
tr, te, _, _ = load()
preds = {}
for sp, t in best_t.items():
    g, q = tr[tr.species == sp], te[te.species == sp]
    S, names = scores(g, q)
    p = rank_with_new(S, names, t)
    preds.update(zip(q.id, p))
    print(f"test {sp}: NEW ranked first for {np.mean([x[0] == NEW for x in p]):.1%}")
write_submission(preds, "submissions/sub02_baseline_v2.csv")
