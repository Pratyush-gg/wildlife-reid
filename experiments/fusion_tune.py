"""Fusion-level changes on top of sub07 (Gemini pillars 3 and 4), run in parallel.

Each (seed, species) is built once into results/D_stack/<seed>_<species>.pkl. Each job then fits every model family
for one feature variant and scores every blend. Jobs only start while enough RAM is free.

python experiments/fusion_tune.py [--workers 6] [--threads 2] [--builds 3] [--min-free 1.0]
"""
import argparse
import os
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
from common import NEW_SHARE_V3, SEEDS, V3, make_split, map5

CACHE = fusion.R / "D_stack"
SCORES = fusion.R / "fusion_tune_scores.pkl"
COUNT = {"hyena": 1217, "leopard": 1574}
T = int(os.environ.get("TUNE_THREADS", "2"))
FAMILIES = ["lr", "hgb", "lgbm", "lgbm_res", "lgbm_mono", "cat", "cat_res"]
VARIANTS = {  # name: (belief rounds, relative features, neighbour features)
    "sub07 features": ([("lr",)], False, False),
    "beliefs from lr+gbm": ([("lr", "hgb")], False, False),
    "round 3": ([("lr",), ("lr", "hgb")], False, False),
    "relative features": ([("lr",)], True, False),
    "neighbour features": ([("lr",)], False, True),
    "relative+neighbour, lr+gbm beliefs": ([("lr", "hgb")], True, True),
}


def sig(z):
    return 1 / (1 + np.exp(-z))


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def signs(X, y, t=0.05):
    X = np.nan_to_num(X)
    Xc, yc = X - X.mean(0), y - y.mean()
    r = Xc.T @ yc / (np.linalg.norm(Xc, axis=0) * np.linalg.norm(yc) + 1e-12)
    return list(np.where(np.abs(r) > t, np.sign(r), 0).astype(int))


class Boost:
    """LightGBM or CatBoost; res starts the trees from the logistic regression log-odds; mono adds monotone signs."""
    def __init__(self, lib, res=False, mono=False):
        self.lib, self.res, self.mono = lib, res, mono

    def _z(self, X):
        return logit(self.lr.predict_proba(X)[:, 1]) if self.res else 0.0

    def fit(self, X, y):
        X, y = np.asarray(X, np.float32), np.asarray(y)
        self.lr = fusion.model("lr").fit(X, y) if self.res else None
        z = self._z(X) if self.res else None
        if self.lib == "lgbm":
            from lightgbm import LGBMClassifier
            kw = dict(monotone_constraints=signs(X, y)) if self.mono else {}
            self.m = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=10, min_child_samples=40,
                                    colsample_bytree=0.6, subsample=0.8, subsample_freq=1, reg_lambda=15,
                                    n_jobs=T, verbose=-1, random_state=0, **kw).fit(X, y, init_score=z)
        else:
            from catboost import CatBoostClassifier
            self.m = CatBoostClassifier(iterations=500, learning_rate=0.05, depth=4, l2_leaf_reg=20, thread_count=T,
                                        verbose=0, random_seed=0, allow_writing_files=False).fit(X, y, baseline=z)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, np.float32)
        raw = self.m.predict(X, raw_score=True) if self.lib == "lgbm" else self.m.predict(X, prediction_type="RawFormulaVal")
        p = sig(raw + self._z(X))
        return np.c_[1 - p, p]


_model = fusion.model
BOOST = {"lgbm": ("lgbm",), "lgbm_res": ("lgbm", True), "lgbm_mono": ("lgbm", True, True),
         "cat": ("cat",), "cat_res": ("cat", True)}
fusion.model = lambda kind: Boost(*BOOST[kind]) if kind in BOOST else _model(kind)


def beliefs(d, Cw, p, pn, tag):
    P, Q = d["P"].copy(), d["Q"].copy()
    qi, j = P.qi.to_numpy(), P.j.to_numpy()
    M = np.zeros((len(Q), len(d["names"])), np.float32)
    M[qi, j] = p
    P[f"{tag}_min"] = fusion.two_hop(Cw, M)[qi, j]
    P[f"{tag}_mul"] = fusion.two_hop(Cw, M, op=np.multiply)[qi, j]
    pn1 = pn[:, None].astype(np.float32)
    Q[f"{tag}_new"] = fusion.two_hop(Cw, pn1)[:, 0]
    Q[f"{tag}_new_mul"] = fusion.two_hop(Cw, pn1, op=np.multiply)[:, 0]
    return dict(d, P=P.merge(Q[[f"{tag}_new", f"{tag}_new_mul"]], left_on="qi", right_index=True, how="left"), Q=Q)


def neighbours(d, Cw, p, pn, k=5):
    """Noisy-OR and summed evidence from the k nearest queries, their new-share, and own round-1 beliefs."""
    P, Q = d["P"].copy(), d["Q"].copy()
    qi, j = P.qi.to_numpy(), P.j.to_numpy()
    C = Cw.copy()
    np.fill_diagonal(C, -np.inf)
    idx = np.argpartition(-C, k, 1)[:, :k]
    W = np.clip(np.take_along_axis(C, idx, 1), 0, 1)
    M = np.zeros((len(Q), len(d["names"])), np.float32)
    M[qi, j] = p
    E = W[:, :, None] * M[idx]
    P["nb_noisy_or"] = (1 - np.prod(1 - E, 1))[qi, j]
    P["nb_sum"] = E.sum(1)[qi, j]
    P["nb_sum_minus_own"] = P.nb_sum - M.max(1)[qi]
    P["r1_self"] = p
    Q["nb_new_wmean"] = (W * pn[idx]).sum(1) / (W.sum(1) + 1e-6)
    Q["nb_new_min"] = pn[idx].min(1)
    Q["nb_wsum"] = W.sum(1)
    Q["r1_self_new"] = pn
    add = ["nb_new_wmean", "nb_new_min", "nb_wsum", "r1_self_new"]
    return dict(d, P=P.merge(Q[add], left_on="qi", right_index=True, how="left"), Q=Q)


def relative(d):
    """Within-query z-score and leave-one-out margin of every source's best score."""
    P = d["P"].copy()
    g = P.groupby("qi")
    for c in [c for c in P.columns if c.startswith("mx")]:
        mean, std, top = g[c].transform("mean"), g[c].transform("std"), g[c].transform("max")
        second = g[c].transform(lambda s: s.nlargest(2).iloc[-1])
        P[f"z_{c}"] = (P[c] - mean) / (std + 1e-9)
        P[f"loo_{c}"] = P[c] - np.where(P[c] >= top, second, top)
    return dict(d, P=P)


def combos(f):
    def avg(*ks, w=None, lg=False):
        w = np.full(len(ks), 1 / len(ks)) if w is None else np.array(w)
        mix = lambda i: (sig(sum(wi * logit(f[k][i]) for wi, k in zip(w, ks))) if lg
                         else sum(wi * f[k][i] for wi, k in zip(w, ks)))
        return mix(0), mix(1), "raw"
    out = {"lr+hgb": avg("lr", "hgb"), "lr+hgb, gbm weight 0.7": avg("lr", "hgb", w=[.3, .7]),
           "lr+hgb, gbm weight 0.3": avg("lr", "hgb", w=[.7, .3]), "lr+hgb, logit average": avg("lr", "hgb", lg=True),
           "lr+hgb, gain ranking": avg("lr", "hgb")[:2] + ("gain",)}
    for k in FAMILIES[2:]:
        out[k] = avg(k)
        out[f"lr+{k}"] = avg("lr", k)
    out["lr+hgb+lgbm"] = avg("lr", "hgb", "lgbm")
    out["lr+hgb+cat"] = avg("lr", "hgb", "cat")
    out["lr+hgb+lgbm+cat"] = avg("lr", "hgb", "lgbm", "cat")
    out["all 7"] = avg(*FAMILIES)
    out["all 7, logit average"] = avg(*FAMILIES, lg=True)
    return out


def sources():
    from encounter_sources import src_kenc
    from final_stack import SOURCES, src_spread
    return [fusion.parse_source(s) for s in SOURCES] + [src_kenc, src_spread]


def build_job(seed, sp):
    from final_stack_submission import query_cos
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    d = fusion.build(f"seed{seed}", g, q, sources())
    d["Cw"] = query_cos(g, q)
    tmp = CACHE / f"{seed}_{sp}.tmp"
    pd.to_pickle(d, tmp)
    os.replace(tmp, CACHE / f"{seed}_{sp}.pkl")
    return ("build", seed, sp, None)


def cell_job(variant, seed, sp):
    rounds, rel, nb = VARIANTS[variant]
    d = pd.read_pickle(CACHE / f"{seed}_{sp}.pkl")
    Cw = d["Cw"]
    if rel:
        d = relative(d)
    for r, ks in enumerate(rounds):
        fits = [fusion.crossfit(d, k, True) for k in ks]
        p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
        d = beliefs(d, Cw, p, pn, f"r{r + 1}")
        if nb and r == 0:
            d = neighbours(d, Cw, p, pn)
    f = {k: fusion.crossfit(d, k, True) for k in FAMILIES}
    s = {c: map5(fusion.rank(d, p, pn, rule, fusion.share0(d), NEW_SHARE_V3[sp]), d["label"], NEW_SHARE_V3[sp])
         for c, (p, pn, rule) in combos(f).items()}
    return ("cell", seed, sp, (variant, s))


def init():
    warnings.filterwarnings("ignore")
    fusion.setup(["K=30"])


def summary(scores, ref_key=("sub07 features", "lr+hgb")):
    ref = {sp: np.array([scores[ref_key, sp][s] for s in SEEDS]) for sp in COUNT}
    rows = []
    for key in sorted({k[0] for k in scores}):
        if any(len(scores.get((key, sp), {})) < len(SEEDS) for sp in COUNT):
            continue
        dsp = {sp: np.array([scores[key, sp][s] for s in SEEDS]) - ref[sp] for sp in COUNT}
        w = sum(COUNT[sp] * dsp[sp] for sp in COUNT) / sum(COUNT.values())
        rows.append((w.mean(), key, dsp["hyena"].mean(), dsp["leopard"].mean(), (w > 0).sum()))
    print(f"\n{'variant':36s} {'blend':26s} {'hyena':>8s} {'leopard':>8s} {'weighted':>9s} better")
    for w, (v, c), h, l, n in sorted(rows, reverse=True):
        flag = "  <-- passes the gate" if w >= 0.005 and n >= 4 else ""
        print(f"{v:36s} {c:26s} {h:+8.4f} {l:+8.4f} {w:+9.4f} {n}/5{flag}")


def args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--builds", type=int, default=3, help="most heavy jobs (feature builds) at once")
    ap.add_argument("--min-free", type=float, default=1.0, help="GB of free RAM needed to start a job")
    a = ap.parse_args()
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "TUNE_THREADS"):
        os.environ[v] = str(a.threads)
    return a


def schedule(todo, fns, on_done, a, heavy=("build",), init=init):
    """Run jobs (kind, *args) with fns[kind]; on_done(job, result) returns follow-up jobs. Starts jobs only while
    at least a.min_free GB is free, at most a.builds heavy ones at once, one new job per 10 s."""
    import psutil
    last, low, running = 0.0, False, {}
    with ProcessPoolExecutor(a.workers, initializer=init, max_tasks_per_child=1) as ex:
        while todo or running:
            free = psutil.virtual_memory().available / 2**30
            nh = sum(1 for j in running.values() if j[0] in heavy)
            pick = next((j for j in todo if j[0] not in heavy or nh < a.builds), None)
            if pick and len(running) < a.workers and free > a.min_free and time.time() - last > 10:
                todo.remove(pick)
                running[ex.submit(fns[pick[0]], *pick[1:])] = pick
                last, low = time.time(), False
            elif pick and len(running) < a.workers and free <= a.min_free and not low:
                print(f"  low RAM ({free:.1f} GB free): waiting before starting more jobs", flush=True)
                low = True
            fin, _ = wait(list(running), timeout=5, return_when=FIRST_COMPLETED) if running else (set(), None)
            for fu in fin:
                todo += on_done(running.pop(fu), fu.result(), free)


def main():
    a = args()
    CACHE.mkdir(exist_ok=True)
    scores = pd.read_pickle(SCORES) if SCORES.exists() else {}
    done = {(v, s, sp) for ((v, c), sp), by in scores.items() if c == "lr+hgb" for s in by}
    todo = [("build", s, sp) for s in SEEDS for sp in COUNT if not (CACHE / f"{s}_{sp}.pkl").exists()]
    todo += [("cell", v, s, sp) for s in SEEDS for sp in COUNT if (CACHE / f"{s}_{sp}.pkl").exists()
             for v in VARIANTS if (v, s, sp) not in done]
    n_cells, t0, finished = len(VARIANTS) * len(SEEDS) * len(COUNT) - len(done), time.time(), [0]

    def on_done(job, out, free):
        kind, seed, sp, res = out
        if kind == "build":
            print(f"built seed {seed} {sp} ({(time.time() - t0) / 60:.0f} min)", flush=True)
            return [("cell", v, seed, sp) for v in VARIANTS]
        variant, s = res
        for c, v in s.items():
            scores.setdefault(((variant, c), sp), {})[seed] = v
        pd.to_pickle(scores, SCORES)
        finished[0] += 1
        print(f"done {variant} seed {seed} {sp}: sub07-blend {s['lr+hgb']:.4f} [{finished[0]}/{n_cells}, "
              f"{(time.time() - t0) / 60:.0f} min, {free:.1f} GB free]", flush=True)
        return []

    schedule(todo, {"build": build_job, "cell": cell_job}, on_done, a)
    summary(scores)
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
