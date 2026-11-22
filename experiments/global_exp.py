"""Global-descriptor experiments. Usage: python experiments/global_exp.py <group>...; appends to results/A_exp.tsv."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from functools import partial

from global_lib import *


def proto(transform, a=0.0, **kw):
    """Identity score = a * max-image cosine + (1-a) * cosine to the identity prototype (mean embedding)."""
    def fn(Fg, Fq, g, q):
        Zg, Zq = transform(Fg, Fq, g, **kw)
        mx, names = aggregate(Zq @ Zg.T, g.identity, "max")
        ids = g.identity.to_numpy()
        P = l2(np.stack([Zg[ids == n].mean(0) for n in names]))
        return a * mx + (1 - a) * (Zq @ P.T), names
    return fn


def mix(*fns, w=None):
    """Weighted sum of image-level score matrices from several methods."""
    w = w or [1 / len(fns)] * len(fns)
    return lambda *a: sum(wi * f(*a) for wi, f in zip(w, fns))


GROUPS = {
    "norm": {
        "L2 (baseline)": cos_method(t_l2),
        "centre(gallery)+L2": cos_method(t_center),
        "centre(gallery+query)+L2": cos_method(t_center, transductive=True),
        "signed sqrt+centre+L2": cos_method(t_power, a=0.5),
        "power0.75+centre+L2": cos_method(t_power, a=0.75),
        "PCA512+L2": cos_method(t_pcaw, d=512, power=0),
        **{f"PCAwhiten{d}+L2": cos_method(t_pcaw, d=d) for d in (128, 512)},
        **{f"PCAwhiten{d} eps{e}+L2": cos_method(t_pcaw, d=d, eps=e) for d in (512, 1024) for e in (0.1, 1.0)},
    },
    "norm2": {
        **{f"PCAwhiten{d} eps{e}+L2": cos_method(t_pcaw, d=d, eps=e) for d, e in ((1024, 3.0), (1500, 1.0), (1500, 3.0))},
        **{f"sqrt -> PCAwhiten{d} eps{e}+L2": cos_method(t_pcaw, d=d, eps=e, base=t_sqrt)
           for d, e in ((512, 1.0), (1024, 1.0), (1024, 3.0))},
    },
    "lda": {
        "LDA LW-shrink (sqrt)": cos_method(t_lda, base=t_sqrt),
        **{f"LDA shrink{s} (sqrt)": cos_method(t_lda, shrink=s, base=t_sqrt) for s in (0.3, 0.6)},
        "LDA LW-shrink (sqrt) pooled species": cos_method(t_lda, base=t_sqrt, pooled=True),
        **{f"WCCN d1024 lam{l} (sqrt)": cos_method(t_wccn, d=1024, lam=l, base=t_sqrt) for l in (0.3, 1.0)},
    },
}

GROUPS["lda2"] = {
    **{f"LDA shrink{s} (sqrt)": cos_method(t_lda, shrink=s, base=t_sqrt) for s in (0.8, 0.9)},
    **{f"WCCN d{d} lam{l} (sqrt)": cos_method(t_wccn, d=d, lam=l, base=t_sqrt) for d, l in ((1024, 0.1), (1500, 0.3), (512, 0.3))},
    "WCCN d1024 lam0.3 (L2+centre)": cos_method(t_wccn, d=1024, lam=0.3),
}

_BASE = partial(t_wccn, d=1024, lam=0.3, base=t_sqrt)  # best transform from the norm/lda groups
_CACHE = {}


def BASE(Fg, Fq, g=None):
    """_BASE, memoised per split."""
    key = (id(Fg), id(Fq))
    if key not in _CACHE:
        _CACHE[key] = _BASE(Fg, Fq, g)
    return _CACHE[key]


BKW = {}
GROUPS["agg"] = {
    "max": (cos_method(BASE, **BKW), "max"),
    "mean": (cos_method(BASE, **BKW), "mean"),
    "top2 mean": (cos_method(BASE, **BKW), "top2"),
    "0.5 max + 0.5 mean": (cos_method(BASE, **BKW), 0.5),
    "prototype": proto(BASE, **BKW),
    **{f"{a} max + {1 - a:.1f} prototype": proto(BASE, a=a, **BKW) for a in (0.3, 0.5, 0.7)},
}
GROUPS["vp"] = {f"opposite-flank penalty {l}": vp_method(cos_method(BASE, **BKW), l) for l in (0.05, 0.1, 0.2, 0.5, 2.0)}
GROUPS["qe"] = {
    **{f"alpha-QE k{k} a{a}": qe_method(BASE, k=k, alpha=a, **BKW) for k, a in ((1, 1.0), (1, 3.0), (2, 3.0), (3, 3.0))},
    **{f"label-DBA {d}": qe_method(BASE, k=0, dba=d, **BKW) for d in (1, 2)},
    **{f"k-reciprocal k1={k1} k2={k2} lam={l}": rerank_method(BASE, k1, k2, l, **BKW)
       for k1, k2, l in ((20, 6, 0.3), (6, 2, 0.3), (4, 1, 0.5))},
}

if __name__ == "__main__":
    with open("results/A_exp.tsv", "a") as f:
        for grp in sys.argv[1:]:
            for name, fn in GROUPS[grp].items():
                r = evaluate(*fn) if isinstance(fn, tuple) else evaluate(fn)
                print(fmt(name, r), flush=True)
                f.write("\t".join([grp, name] + [f"{r[sp][k]:.4f}" for sp in SPECIES for k in ("map", "std", "closed", "hard")]) + "\n")
                f.flush()
