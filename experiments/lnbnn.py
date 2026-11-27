"""Whole-gallery LNBNN (as in HotSpotter) and the leopard candidate rescue used in sub08.

Each RootSIFT keypoint of a query image finds its 20 nearest keypoints among all gallery photos of its species
(a faiss index), and votes for those photos by d(21st neighbour) - d(neighbour). Background that many animals
share gives small votes; a coat spot only one animal has gives a big one. make_cand then adds up to 10 animals
with the most votes (summed over each animal's photos) that the WCCN top 30 left out.

python experiments/lnbnn.py leopard    writes results/B_lnbnn_leopard_<split>.npz for the 5 seeds and test (~15 min)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import SEEDS, V3, load, make_split

R = fusion.R
SPLITS = [f"seed{s}" for s in SEEDS] + ["test"]


def lnbnn_job(sp, k_search=64, kv=20, nlist=8192, nprobe=8, keep=300, chunk=40):
    """LNBNN votes of every query image against the gallery of every split; keeps the top `keep` photos per query."""
    import faiss
    from sift_match import PK, prep
    faiss.omp_set_num_threads(8)
    tr, te = load()[:2]
    desc, off = np.load(PK / "desc.npy", mmap_mode="r"), np.load(PK / "off.npy")
    pos = pd.Index(np.load(PK / "ids.npy"))
    img = pd.concat([tr[tr.species == sp].id, te[te.species == sp].id]).to_numpy()
    ii = pos.get_indexer(img)
    cnt = off[ii + 1] - off[ii]
    owner = np.repeat(np.arange(len(img)), cnt).astype(np.int32)  # image of each keypoint
    rows = lambda sel: np.concatenate([np.arange(off[k], off[k + 1]) for k in ii[sel]])
    gmask, qmask = {}, {}
    for s in SPLITS:
        gal, qry = (tr, te) if s == "test" else make_split(int(s[4:]), **V3)
        gmask[s] = np.isin(img, gal[gal.species == sp].id)
        qmask[s] = np.isin(img, qry[qry.species == sp].id)
    # one index over all images of the species; each split only counts neighbours in its own gallery
    rng = np.random.default_rng(0)
    all_rows = rows(np.arange(len(img)))
    sample = np.sort(rng.choice(all_rows, min(320_000, len(all_rows)), replace=False))
    index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(128), 128, nlist, faiss.ScalarQuantizer.QT_8bit)
    index.train(prep(desc[sample]))
    for a in range(0, len(all_rows), 200_000):
        index.add(prep(desc[all_rows[a:a + 200_000]]))
    index.nprobe = nprobe
    out = {s: [] for s in SPLITS}
    for c in range(0, len(img), chunk):
        sel = np.arange(c, min(c + chunk, len(img)))
        D, I = index.search(prep(desc[rows(sel)]), k_search)
        D, nb = np.sqrt(np.maximum(D, 0)), owner[np.maximum(I, 0)]
        qo = np.repeat(sel, cnt[sel])
        for s in SPLITS:
            m = qmask[s][qo]
            if not m.any():
                continue
            valid = gmask[s][nb[m]] & (I[m] >= 0)
            cum = np.cumsum(valid, 1)
            take = valid & (cum <= kv)
            nxt = valid & (cum == kv + 1)
            dn = np.where(nxt.any(1), D[m][np.arange(m.sum()), nxt.argmax(1)], D[m][:, -1])
            vote = np.maximum(dn[:, None] - D[m], 0) * take
            f = pd.DataFrame({"q": np.repeat(qo[m], k_search), "g": nb[m].ravel(), "v": vote.ravel()})
            f = f[f.v > 0].groupby(["q", "g"], as_index=False).v.sum()
            out[s].append(f.sort_values("v", ascending=False).groupby("q").head(keep))
    for s in SPLITS:
        f = pd.concat(out[s]) if out[s] else pd.DataFrame({"q": [], "g": [], "v": []})
        np.savez(R / f"B_lnbnn_{sp}_{s}.npz", qid=img[f.q.to_numpy(int)], gid=img[f.g.to_numpy(int)],
                 score=f.v.to_numpy(np.float32))
    return ("lnbnn", None, sp, len(img))


def gallery_job(sp, split, kv=20, nlist=4096, nprobe=16, keep=300, prefix="B_lnbnn2"):
    """Gallery-only LNBNN (version 2): one index per split holding only that split's gallery descriptors, so every
    neighbour can vote and the background distance is always the 21st gallery neighbour.
    Writes results/B_lnbnn2_<sp>_<split>.npz."""
    import faiss
    from sift_match import PK, prep
    faiss.omp_set_num_threads(8)
    tr, te = load()[:2]
    gal, qry = (tr, te) if split == "test" else make_split(int(split[4:]), **V3)
    desc, off = np.load(PK / "desc.npy", mmap_mode="r"), np.load(PK / "off.npy")
    pos = pd.Index(np.load(PK / "ids.npy"))
    gid, qid = gal[gal.species == sp].id.to_numpy(), qry[qry.species == sp].id.to_numpy()
    gi, qi = pos.get_indexer(gid), pos.get_indexer(qid)
    rows = lambda ii: np.concatenate([np.arange(off[k], off[k + 1]) for k in ii])
    g_rows = rows(gi)
    owner = np.repeat(np.arange(len(gid)), off[gi + 1] - off[gi]).astype(np.int32)
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(g_rows, min(200_000, len(g_rows)), replace=False))
    index = faiss.IndexIVFScalarQuantizer(faiss.IndexFlatL2(128), 128, nlist, faiss.ScalarQuantizer.QT_8bit)
    index.train(prep(desc[sample]))
    for a in range(0, len(g_rows), 200_000):
        index.add(prep(desc[g_rows[a:a + 200_000]]))
    index.nprobe = nprobe
    out, short = [], 0
    for c in range(0, len(qi), 40):
        ii = qi[c:c + 40]
        cnt = off[ii + 1] - off[ii]
        if not cnt.sum():
            continue
        D, I = index.search(prep(desc[rows(ii)]), kv + 1)
        ok = I >= 0
        short += int((ok.sum(1) < kv + 1).sum())
        D = np.sqrt(np.maximum(D, 0))
        dn = np.where(ok[:, kv], D[:, kv], np.where(ok, D, 0).max(1))
        vote = np.maximum(dn[:, None] - D[:, :kv], 0) * ok[:, :kv]
        q = np.repeat(np.arange(c, c + len(ii)), cnt)
        f = pd.DataFrame({"q": np.repeat(q, kv), "g": owner[np.maximum(I[:, :kv], 0)].ravel(), "v": vote.ravel()})
        f = f[f.v > 0].groupby(["q", "g"], as_index=False).v.sum()
        out.append(f.sort_values("v", ascending=False).groupby("q").head(keep))
    f = pd.concat(out)
    np.savez(R / f"{prefix}_{sp}_{split}.npz", qid=qid[f.q.to_numpy(int)], gid=gid[f.g.to_numpy(int)],
             score=f.v.to_numpy(np.float32), params=np.array(f"gallery-only kv={kv} nlist={nlist} nprobe={nprobe}"))
    return ("lnbnn2", split, sp, short)


def make_src(prefix="B_lnbnn"):
    def src(split, g, q):
        """LNBNN votes as a query x gallery score matrix (0 where a photo got no vote)."""
        z = np.load(R / f"{prefix}_{g.species.iloc[0]}_{split}.npz", allow_pickle=True)
        qi, gi = pd.Index(q.id).get_indexer(z["qid"]), pd.Index(g.id).get_indexer(z["gid"])
        ok = (qi >= 0) & (gi >= 0)
        S = np.zeros((len(q), len(g)), np.float32)
        np.maximum.at(S, (qi[ok], gi[ok]), z["score"][ok])
        return S
    return src


src_lnbnn = make_src("B_lnbnn")    # sub08: one index over all images, non-gallery neighbours dropped after the search
src_lnbnn2 = make_src("B_lnbnn2")  # gallery-only search (gallery_job)


def make_cand(how, base=30, extra=10, src=src_lnbnn):
    """Candidate animals for fusion.CAND: the WCCN top `base`, then up to `extra` animals outside it with the most
    LNBNN votes ('sum' over the animal's photos or its best photo 'max'), padded with WCCN ranks 31+.
    how=None gives the plain WCCN top base + extra."""
    def cand(prim, split, g, q, names):
        order = np.argsort(-prim, 1, kind="stable")
        if how is None:
            return order[:, :base + extra]
        S = src(split, g, q)
        codes = pd.Index(names).get_indexer(g.identity)
        A = np.zeros((len(q), len(names)), np.float32)
        (np.add if how == "sum" else np.maximum).at(A, (np.arange(len(q))[:, None], codes[None]), S)
        out = np.empty((len(q), base + extra), int)
        for r in range(len(q)):
            top = set(order[r, :base])
            ex = [c for c in np.argsort(-A[r])[:base + extra] if A[r, c] > 0 and c not in top][:extra]
            fill = [c for c in order[r, base:] if c not in set(ex)][:extra - len(ex)]
            out[r] = np.r_[order[r, :base], ex, fill]
        return out
    return cand


if __name__ == "__main__":
    for sp in sys.argv[1:] or ["leopard"]:
        lnbnn_job(sp)
