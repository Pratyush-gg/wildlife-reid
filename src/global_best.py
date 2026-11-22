"""Evaluate the best global descriptor; with a prefix argument also write results/<prefix>_<split>.npz
(<species>_S queries x gallery, <species>_qid, <species>_gid) for seed0..4 and test."""
import sys

import numpy as np

from common import load
from global_lib import CTX, SPECIES, SEEDS, cos_method, evaluate, feats, fmt, split, t_pcaw, t_sqrt, t_lda, t_wccn

NAME = "WCCN: signed sqrt + centre + L2, PCA 1024, within-identity whitening (lam=0.3), cosine"
BEST = cos_method(t_wccn, d=1024, lam=0.3, base=t_sqrt)


def dump(path, parts):
    out = {}
    for sp, (g, q, Fg, Fq, go, Fo) in parts.items():
        CTX["other"] = (Fo, go)
        out[f"{sp}_S"] = BEST(Fg, Fq, g, q).astype(np.float32)
        out[f"{sp}_qid"], out[f"{sp}_gid"] = q.id.to_numpy().astype(str), g.id.to_numpy().astype(str)
        assert out[f"{sp}_S"].shape == (len(q), len(g))
    np.savez_compressed(path, **out)
    print("wrote", path)


if __name__ == "__main__":
    print(fmt(NAME, evaluate(BEST)))
    if len(sys.argv) < 2:
        sys.exit()
    prefix = sys.argv[1]
    other = lambda sp: SPECIES[1 - SPECIES.index(sp)]
    for seed in SEEDS:
        s = split(seed)
        dump(f"results/{prefix}_seed{seed}.npz",
             {sp: (*s[sp], s[other(sp)][0], s[other(sp)][2]) for sp in SPECIES})
    tr, te, _, _ = load()
    parts = {}
    for sp in SPECIES:
        g, q = tr[tr.species == sp].reset_index(drop=True), te[te.species == sp].reset_index(drop=True)
        go = tr[tr.species == other(sp)].reset_index(drop=True)
        parts[sp] = (g, q, feats(g), feats(q), go, feats(go))
    dump(f"results/{prefix}_test.npz", parts)
