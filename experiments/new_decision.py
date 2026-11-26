"""Gemini round 5: the known-vs-new decision of sub07.

Step 0: oracle ceiling for placing NEW, the loss split by the true animal's rank, a reliability table around the
NEW / c1 swap, and a 2-parameter recalibration of P(new) chosen on 4 seeds and scored on the 5th.
Step 1: a direct "c_k vs NEW" classifier trained only on queries whose answer is c_k or NEW, weighted by what the
swap is worth in MAP@5, and NEW placed where the expected MAP@5 is highest. Also a rank-1-only version.
Steps 2-3: the same with extreme-value (Gumbel) tail scores, LOF and tight-clique features added.

python experiments/new_decision.py [--workers 7] [--threads 2]
"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
import fusion_tune as ft
from common import NEW, NEW_SHARE_V3, SEEDS, V3, make_split
from encounter_sources import wccn

OOF = ft.CACHE / "oof"
DELTA = np.array([1 / 2, 1 / 6, 1 / 12, 1 / 20, 1 / 5])  # MAP@5 change when NEW moves ahead of c_k, k = 1..5
EULER = 0.5772


def gumbel_nlsf(s, mu, beta):
    z = np.clip((s - mu) / np.maximum(beta, 1e-6), -20, 20)
    return -np.log(np.clip(-np.expm1(-np.exp(-z)), 1e-300, None))


def moments(x, axis):
    beta = np.nanstd(x, axis) * np.sqrt(6) / np.pi
    return np.nanmean(x, axis) - EULER * beta, beta


def oof_job(seed, sp):
    d = pd.read_pickle(ft.CACHE / f"{seed}_{sp}.pkl")
    Cw = d["Cw"]
    d = ft.beliefs(d, Cw, *fusion.crossfit(d, "lr", True), "r1")
    fits = [fusion.crossfit(d, k, True) for k in ("lr", "hgb")]
    p, pn = np.mean([f[0] for f in fits], 0), np.mean([f[1] for f in fits], 0)
    gal, qry = make_split(seed, **V3)
    g, q = gal[gal.species == sp], qry[qry.species == sp].reset_index(drop=True)
    Zg, Zq = wccn(g, q)
    names, J = d["names"], len(d["names"])
    codes = pd.Index(names).get_indexer(g.identity)
    P = d["P"]
    qi, j = P.qi.to_numpy(), P.j.to_numpy()

    def by_animal(S):
        M = np.full((len(S), J), -np.inf, np.float32)
        np.maximum.at(M, (np.arange(len(S))[:, None], codes[None]), S)
        return M

    Sgg = Zg @ Zg.T
    A = by_animal(Sgg)
    A[np.arange(len(g)), codes] = np.nan
    top = np.where(A >= np.nanquantile(A, 0.8, axis=0), A, np.nan)  # impostor tail of each animal
    mu, beta = moments(top, 0)
    Sq = by_animal(Zq @ Zg.T)
    evt_animal = gumbel_nlsf(Sq[qi, j], mu[j], beta[j])

    Dgg = 1 - Sgg
    Dgg[codes[:, None] == codes[None]] = np.inf
    kd = np.partition(Dgg, 4, 1)[:, 4]
    Dq = 1 - Zq @ Zg.T
    nn = np.argpartition(Dq, 5, 1)[:, :5]
    lof = np.partition(Dq, 4, 1)[:, 4] / np.maximum(kd[nn].mean(1), 1e-6)

    T = np.full((len(q), int(P["rank"].max()) + 1), np.nan)
    T[qi, P["rank"].to_numpy()] = Sq[qi, j]
    T = -np.sort(-T, 1)
    mu_q, beta_q = moments(T[:, 1:], 1)
    evt_q = gumbel_nlsf(T[:, 0], mu_q, beta_q)

    C = Cw.copy()
    np.fill_diagonal(C, -np.inf)
    nb = np.argpartition(-C, 3, 1)[:, :3]
    A3 = np.zeros(C.shape, bool)
    A3[np.arange(len(C))[:, None], nb] = True
    tight = (A3 & A3.T) | np.eye(len(C), dtype=bool)
    M = np.zeros((len(q), J), np.float32)
    M[qi, j] = p
    ceil = np.zeros(len(P))
    for a in range(len(q)):
        rows = np.flatnonzero(qi == a)
        ceil[rows] = M[tight[a]][:, j[rows]].max(0)
    extra_P = pd.DataFrame({"evt_animal": evt_animal, "clique_ceiling": ceil})
    extra_Q = pd.DataFrame({"lof": lof, "evt_qtail": evt_q, "clique_size": tight.sum(1),
                            "clique_best": np.array([M[tight[a]].max() for a in range(len(q))])})
    OOF.mkdir(exist_ok=True)
    pd.to_pickle(dict(d=d, p=p, pn=pn, extra_P=extra_P, extra_Q=extra_Q), OOF / f"{seed}_{sp}.pkl")
    return ("oof", seed, sp, None)


def table(o, sp):
    """Known candidates in sub07 order, the true animal's position, and per-query weights."""
    d, p, pn = o["d"], o["p"], o["pn"]
    P = d["P"].assign(p=p).sort_values(["qi", "p"], ascending=[True, False])
    P["k"] = P.groupby("qi").cumcount()
    nq = len(d["Q"])
    lab = np.asarray(d["label"])
    is_new = lab == NEW
    t = np.full(nq, 99)
    hit = P[P.y == 1]
    t[hit.qi.to_numpy()] = hit.k.to_numpy()
    K = np.full((nq, 30), -1.0)
    K[P.qi.to_numpy(), P.k.to_numpy()] = P.p.to_numpy()
    pi0, pi = fusion.share0(d), NEW_SHARE_V3[sp]
    snew = pn * (pi / (1 - pi)) / (pi0 / (1 - pi0))
    w = np.where(is_new, pi / is_new.sum(), (1 - pi) / (~is_new).sum())
    return dict(P=P, K=K, t=t, is_new=is_new, pn=pn, snew=snew, w=w, odds=(pi / (1 - pi)) / (pi0 / (1 - pi0)))


def score(tb, slot):
    """Weighted MAP@5 with known order fixed and NEW inserted before known position slot (0..5)."""
    t, is_new = tb["t"], tb["is_new"]
    pos = np.where(is_new, slot, t + (slot <= t))
    return float((tb["w"] * np.where(pos < 5, 1 / (pos + 1), 0)).sum())


def sub07_slot(tb, snew=None):
    snew = tb["snew"] if snew is None else snew
    return np.minimum((tb["K"][:, :5] > snew[:, None]).sum(1), 5)


def best_slot(pk):
    """pk[q, k] = P(c_k wins | c_k or NEW); NEW goes where the expected MAP@5 is highest."""
    gain = np.cumsum(DELTA * (2 * pk - 1), 1)
    gain = np.c_[np.zeros(len(pk)), gain]
    return gain.argmax(1)


def comparator(tb, o, extras, ks=range(5)):
    """Out-of-fold P(c_k beats NEW) for the top-5 known candidates, trained only on c_k-or-NEW answers."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = o["d"]
    P = tb["P"]
    if extras:
        P = P.join(o["extra_P"])
    P = P[P.k < 5]
    Q = d["Q"].drop(columns=["is_new"], errors="ignore")
    if extras:
        Q = pd.concat([Q, o["extra_Q"]], axis=1)
    X = P.drop(columns=[c for c in ("qi", "j", "y") if c in P.columns]).reset_index(drop=True)
    X = pd.concat([X, Q.iloc[P.qi.to_numpy()].reset_index(drop=True).add_prefix("q_")], axis=1)
    qi, k = P.qi.to_numpy(), P.k.to_numpy()
    K = tb["K"]
    X["pn"], X["snew"] = tb["pn"][qi], tb["snew"][qi]
    X["lr_vs_new"] = np.log(np.clip(X.p, 1e-6, 1)) - np.log(np.clip(X.snew, 1e-6, 1))
    X["margin_next"] = X.p - np.where(k < 29, K[qi, np.minimum(k + 1, 29)], 0)
    X["gap_top"] = K[qi, 0] - X.p
    y_new, y_k = tb["is_new"][qi], tb["t"][qi] == k
    use = (y_new | y_k) & np.isin(k, list(ks))
    wt = DELTA[k] * tb["w"][qi]
    out = np.full((len(K), 5), 0.5)
    for c in [c for c in X.columns if X[c].dtype == object]:
        X = X.drop(columns=c)
    for tr, te in GroupKFold(5).split(X, groups=np.asarray(d["group"])[qi]):
        trm = np.zeros(len(X), bool)
        trm[tr] = True
        trm &= use
        m = np.zeros(len(X), bool)
        m[te] = True
        m &= np.isin(k, list(ks))
        yy, ww = y_k[trm].astype(int), wt[trm] / wt[trm].mean()
        lr = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        lr.fit(X[trm], yy, logisticregression__sample_weight=ww)
        hgb = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=0).fit(X[trm], yy, sample_weight=ww)
        out[qi[m], k[m]] = (lr.predict_proba(X[m])[:, 1] + hgb.predict_proba(X[m])[:, 1]) / 2
    return out


def main():
    a = ft.args()
    t0 = time.time()
    todo = [("oof", s, sp) for s in SEEDS for sp in ft.COUNT if not (OOF / f"{s}_{sp}.pkl").exists()]
    if todo:
        ft.schedule(todo, {"oof": oof_job}, lambda job, out, free: print(
            f"oof seed {out[1]} {out[2]} ({(time.time() - t0) / 60:.0f} min, {free:.1f} GB free)", flush=True) or [], a)
    O = {(s, sp): pd.read_pickle(OOF / f"{s}_{sp}.pkl") for s in SEEDS for sp in ft.COUNT}
    TB = {key: table(o, key[1]) for key, o in O.items()}
    res = {}

    print("\nStep 0: oracle ceiling and loss split")
    for sp in ft.COUNT:
        base, orc, split = [], [], {"rank 2 behind NEW": 0, "rank 3-5 behind NEW": 0, "rank 6+ behind NEW": 0}
        for s in SEEDS:
            tb = TB[s, sp]
            slot = sub07_slot(tb)
            base.append(score(tb, slot))
            orc.append(score(tb, np.where(tb["is_new"], 0, 5)))
            t, kn = tb["t"], ~tb["is_new"]
            behind = kn & (t < 30) & (slot <= t)
            for name, m in (("rank 2 behind NEW", t == 0), ("rank 3-5 behind NEW", (t >= 1) & (t <= 3)),
                            ("rank 6+ behind NEW", t >= 4)):
                pos = t + 1
                now = np.where(pos < 5, 1 / (pos + 1), 0)
                fixed = np.where(t < 5, 1 / (t + 1), 0)
                split[name] += float((tb["w"] * (fixed - now) * (behind & m)).sum()) / len(SEEDS)
        print(f"  {sp}: sub07 {np.mean(base):.4f}, oracle NEW placement {np.mean(orc):.4f} "
              f"(+{np.mean(orc) - np.mean(base):.4f}). Gain from moving NEW below the true animal: " +
              ", ".join(f"{n} +{v:.4f}" for n, v in split.items()))
        res["sub07", sp] = np.array(base)

    print("\nStep 0: reliability where NEW and c1 are the top two (all seeds)")
    for sp in ft.COUNT:
        rows = []
        for s in SEEDS:
            tb = TB[s, sp]
            top2 = np.sort(np.c_[tb["K"][:, :2], tb["snew"]], 1)[:, -2:]
            m = (np.minimum(tb["K"][:, 0], tb["snew"]) >= top2[:, 0])
            rows.append(pd.DataFrame({"diff": (tb["snew"] - tb["K"][:, 0])[m], "new": tb["is_new"][m],
                                      "c1": (tb["t"] == 0)[m]}))
        r = pd.concat(rows)
        r["bin"] = pd.cut(r["diff"], [-1, -0.3, -0.1, -0.05, 0, 0.05, 0.1, 0.2, 0.4, 1])
        tab = r.groupby("bin", observed=True).agg(n=("new", "size"), NEW_rate=("new", "mean"), c1_rate=("c1", "mean"))
        print(f"  {sp}: P(new)-P(c1) bin, count, share truly NEW, share truly c1")
        print(tab.round(3).to_string().replace("\n", "\n    "))

    print("\nStep 0: recalibrated P(new) = sigmoid(a*logit(pn) + b), chosen on 4 seeds, scored on the 5th")
    grid = [(x, y) for x in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0) for y in np.linspace(-2, 2, 21)]
    lg = lambda v: np.log(np.clip(v, 1e-6, 1 - 1e-6) / (1 - np.clip(v, 1e-6, 1 - 1e-6)))
    for sp in ft.COUNT:
        sc = {(s, ab): score(TB[s, sp], sub07_slot(TB[s, sp], 1 / (1 + np.exp(-(ab[0] * lg(TB[s, sp]["pn"]) + ab[1] +
                                                                              np.log(TB[s, sp]["odds"]))))))
              for s in SEEDS for ab in grid}
        out = []
        for s in SEEDS:
            best = max(grid, key=lambda ab: np.mean([sc[o, ab] for o in SEEDS if o != s]))
            out.append(sc[s, best])
        res["recalibrated P(new)", sp] = np.array(out)

    print("\nStep 1-3: c_k vs NEW comparator", flush=True)
    for name, extras, ks in (("c_k vs NEW", False, range(5)), ("c_k vs NEW + EVT/LOF/clique", True, range(5)),
                             ("rank-1 specialist", False, [0]), ("rank-1 specialist + EVT/LOF/clique", True, [0])):
        for sp in ft.COUNT:
            out = []
            for s in SEEDS:
                tb = TB[s, sp]
                pk = comparator(tb, O[s, sp], extras, ks)
                if list(ks) == [0]:
                    slot = sub07_slot(tb)
                    slot = np.where(pk[:, 0] < 0.5, 0, np.maximum(slot, 1))
                else:
                    slot = best_slot(pk)
                out.append(score(tb, slot))
            res[name, sp] = np.array(out)
        print(f"  {name} done ({(time.time() - t0) / 60:.0f} min)", flush=True)

    print(f"\n{'method':38s} {'hyena':>8s} {'leopard':>8s} {'weighted':>9s} better")
    for name in dict.fromkeys(n for n, _ in res):
        dsp = {sp: res[name, sp] - res["sub07", sp] for sp in ft.COUNT}
        w = sum(ft.COUNT[sp] * dsp[sp] for sp in ft.COUNT) / sum(ft.COUNT.values())
        flag = "  <-- passes the gate" if w.mean() >= 0.005 and (w > 0).sum() >= 4 else ""
        print(f"{name:38s} {dsp['hyena'].mean():+8.4f} {dsp['leopard'].mean():+8.4f} {w.mean():+9.4f} {(w > 0).sum()}/5{flag}")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
