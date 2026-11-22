"""Reproduce submission sub02: PCA-whitened (1024, eps 1) scores fused with MiewID cosine."""
import numpy as np
import pandas as pd

import fusion
from fusion_prior import predict_test

OUT, BACKUP = "submissions/repro_sub02.csv", "submissions/D_fusion_npz-A_best_miewid.csv"


def dump_pcaw():
    from common import load
    from global_lib import SEEDS, SPECIES, cos_method, feats, split, t_pcaw
    fn = cos_method(t_pcaw, d=1024, eps=1.0)

    def dump(path, parts):
        out = {}
        for sp, (g, q, Fg, Fq) in parts.items():
            out[f"{sp}_S"] = fn(Fg, Fq, g, q).astype(np.float32)
            out[f"{sp}_qid"], out[f"{sp}_gid"] = q.id.to_numpy().astype(str), g.id.to_numpy().astype(str)
        np.savez_compressed(path, **out)
        print("wrote", path)

    for seed in SEEDS:
        dump(f"results/A_pcaw_seed{seed}.npz", split(seed))
    tr, te, _, _ = load()
    parts = {}
    for sp in SPECIES:
        g, q = tr[tr.species == sp].reset_index(drop=True), te[te.species == sp].reset_index(drop=True)
        parts[sp] = (g, q, feats(g), feats(q))
    dump("results/A_pcaw_test.npz", parts)


def compare(a, b):
    A, B = pd.read_csv(a).set_index("id").predictions, pd.read_csv(b).set_index("id").predictions
    B = B[A.index]
    top1 = A.str.split().str[0] == B.str.split().str[0]
    print(f"{a} vs {b}: identical rows {np.mean(A == B):.2%}, same top-1 {top1.mean():.2%}, "
          f"same NEW-first {np.mean((A.str.split().str[0] == 'new_individual') == (B.str.split().str[0] == 'new_individual')):.2%}")


if __name__ == "__main__":
    dump_pcaw()
    srcs, tag = fusion.setup(["npz:A_pcaw", "miewid", "r1"])
    V = fusion.splits([fusion.parse_source(s) for s in srcs])
    predict_test(V, srcs, tag, OUT)
    compare(OUT, BACKUP)
