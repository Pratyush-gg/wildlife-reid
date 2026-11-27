"""Check of the LNBNN search used in sub08 (leopards): the index holds every image of the species and non-gallery
neighbours are dropped after the search. How often are fewer than 21 gallery neighbours left, and do the votes
change against an exact search over the gallery only?

python experiments/lnbnn_check.py [--n 150] [--exact 12]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from common import V3, load, make_split
from sift_match import PK, prep


def votes(D, owner_ids, kv=20):
    """LNBNN votes per gallery image from distances D (rows sorted) whose columns are all gallery neighbours."""
    dn = D[:, kv] if D.shape[1] > kv else D[:, -1]
    v = np.maximum(dn[:, None] - D[:, :kv], 0)
    return pd.DataFrame({"g": owner_ids[:, :kv].ravel(), "v": v.ravel()}).groupby("g").v.sum()


def main(n, n_exact, sp="leopard", k_search=64, kv=20):
    import faiss
    faiss.omp_set_num_threads(8)
    tr, te = load()[:2]
    desc, off = np.load(PK / "desc.npy", mmap_mode="r"), np.load(PK / "off.npy")
    pos = pd.Index(np.load(PK / "ids.npy"))
    img = pd.concat([tr[tr.species == sp].id, te[te.species == sp].id]).to_numpy()
    ii = pos.get_indexer(img)
    cnt = off[ii + 1] - off[ii]
    owner = np.repeat(np.arange(len(img)), cnt).astype(np.int32)
    rows = lambda sel: np.concatenate([np.arange(off[k], off[k + 1]) for k in ii[sel]])
    all_rows = rows(np.arange(len(img)))
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(all_rows, min(320_000, len(all_rows)), replace=False))
    index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(128), 128, 8192, faiss.ScalarQuantizer.QT_8bit)
    index.train(prep(desc[sample]))
    for a in range(0, len(all_rows), 200_000):
        index.add(prep(desc[all_rows[a:a + 200_000]]))
    index.nprobe = 8
    ident = pd.Series(pd.concat([tr, te]).set_index("id").identity.reindex(img).to_numpy())
    for split in ("seed0", "test"):
        gal, qry = (tr, te) if split == "test" else make_split(0, **V3)
        gm = np.isin(img, gal[gal.species == sp].id)
        qidx = np.flatnonzero(np.isin(img, qry[qry.species == sp].id))
        qs = np.sort(rng.choice(qidx, min(n, len(qidx)), replace=False))
        valid_counts, overlap = [], []
        g_rows = rows(np.flatnonzero(gm))
        g_owner = owner[np.searchsorted(all_rows, g_rows)]
        for t, qi in enumerate(qs):
            Q = prep(desc[rows(np.array([qi]))])
            if not len(Q):
                continue
            D, I = index.search(Q, k_search)
            D, nb = np.sqrt(np.maximum(D, 0)), owner[np.maximum(I, 0)]
            valid = gm[nb] & (I >= 0)
            valid_counts.append(valid.sum(1))
            if t < n_exact:  # exact gallery-only neighbours, in chunks
                bestD = np.full((len(Q), kv + 1), np.inf, np.float32)
                bestG = np.zeros((len(Q), kv + 1), np.int32)
                for a in range(0, len(g_rows), 20_000):
                    G = prep(desc[g_rows[a:a + 20_000]])
                    d = np.sqrt(np.maximum(2 - 2 * Q @ G.T, 0))
                    cd = np.c_[bestD, d]
                    cg = np.c_[bestG, np.broadcast_to(g_owner[a:a + 20_000], d.shape)]
                    o = np.argsort(cd, 1)[:, :kv + 1]
                    bestD, bestG = np.take_along_axis(cd, o, 1), np.take_along_axis(cg, o, 1)
                exact = votes(bestD, bestG, kv)
                cum = np.cumsum(valid, 1)
                take = valid & (cum <= kv)
                nxt = valid & (cum == kv + 1)
                dn = np.where(nxt.any(1), D[np.arange(len(D)), nxt.argmax(1)], D[:, -1])
                v = np.maximum(dn[:, None] - D, 0) * take
                used = pd.DataFrame({"g": nb.ravel(), "v": v.ravel()}).groupby("g").v.sum()
                top10 = lambda s: set(pd.Series(s.to_numpy(), index=ident[s.index].to_numpy())
                                      .groupby(level=0).sum().nlargest(10).index)
                overlap.append(len(top10(used) & top10(exact)) / 10)
        vc = np.concatenate(valid_counts)
        print(f"{split}: {len(qs)} query images, {len(vc)} keypoints. Gallery neighbours among the 64: median {np.median(vc):.0f}; "
              f"fewer than 21 for {np.mean(vc < 21):.1%} of keypoints, fewer than 10 for {np.mean(vc < 10):.1%}", flush=True)
        if overlap:
            print(f"  top-10 LNBNN animals, as used vs exact gallery-only search ({len(overlap)} images): "
                  f"mean overlap {np.mean(overlap):.0%}, min {np.min(overlap):.0%}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--exact", type=int, default=12)
    a = ap.parse_args()
    main(a.n, a.exact)
