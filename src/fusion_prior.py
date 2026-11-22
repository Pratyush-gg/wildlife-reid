"""Prior-shift checks and the test submission; run after fusion.py with the same sources."""
import sys

import numpy as np
import pandas as pd
from sklearn.neighbors import KernelDensity

from common import NEW, SEEDS, load, map5, write_submission
from fusion import (R, SPECIES, adjust, build, em_prior, fit_predict, parse_source, rank, setup,
                    rank_baseline, share0, subset)

KIND, TT, RULE = "lr", True, "raw"
SHARES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
REPS = 10
T_GRID = np.round(np.arange(-0.20, 1.00, 0.01), 2)  # wide: whitened scores sit lower


def kde_mix(x_new, x_known, x):
    """EM estimate of the share of new in x, with KDE class densities."""
    f = [np.exp(KernelDensity(bandwidth=0.02).fit(r[:, None]).score_samples(x[:, None])) for r in (x_new, x_known)]
    pi = 0.5
    for _ in range(300):
        pi = (pi * f[0] / (pi * f[0] + (1 - pi) * f[1] + 1e-300)).mean()
    return pi


def resample(d, share, rng):
    """Largest query mask with the requested new share."""
    new = d["label"] == NEW
    n_new, n_kn = new.sum(), (~new).sum()
    if n_new / (n_new + n_kn) > share:
        n_new = int(share * n_kn / (1 - share))
    else:
        n_kn = int(n_new * (1 - share) / share)
    m = np.zeros(len(new), bool)
    m[rng.choice(np.flatnonzero(new), n_new, replace=False)] = True
    m[rng.choice(np.flatnonzero(~new), n_kn, replace=False)] = True
    return m


def top1_ref(ds):
    return (np.concatenate([d["Q"].top1[d["label"] == NEW] for d in ds]),
            np.concatenate([d["Q"].top1[d["label"] != NEW] for d in ds]))


def main(src_names, probe=None):
    src_names, tag = setup(src_names)
    z = pd.read_pickle(R / f"D_val_{tag}.pkl")
    V, oof = z["V"], z["oof"]
    rng = np.random.default_rng(0)
    est, sens = [], []
    for sp in SPECIES:
        ds = [V[s, sp] for s in SEEDS]
        oo = oof[sp, KIND, TT]
        # does EM recover a known new share (KDE reference = the other seeds)
        for share in SHARES:
            e_em, e_kde, e_mean = [], [], []
            for si, (d, (p, pn)) in enumerate(zip(ds, oo)):
                xn, xk = top1_ref([V[s, sp] for s in SEEDS if s != SEEDS[si]])
                for _ in range(REPS):
                    m = resample(d, share, rng)
                    e_em.append(em_prior(pn[m], share0(d)))
                    e_kde.append(kde_mix(xn, xk, d["Q"].top1.to_numpy()[m]))
                    e_mean.append(pn[m].mean())
            est.append(dict(species=sp, true=share, EM=np.mean(e_em), EM_sd=np.std(e_em),
                            KDE=np.mean(e_kde), KDE_sd=np.std(e_kde), mean_pnew=np.mean(e_mean)))
        # MAP@5 sensitivity to assumed vs true share
        nk = lambda d, pr: np.array([map5(pr, d["label"], 1.0), map5(pr, d["label"], 0.0)])
        B = np.array([[nk(d, rank_baseline(d, t)) for t in T_GRID] for d in ds])  # seeds x T x 2
        F = {a: np.array([nk(d, rank(d, p, pn, RULE, share0(d), a if a else share0(d))) for d, (p, pn) in zip(ds, oo)])
             for a in (None,) + SHARES}  # seeds x 2
        w = lambda X, s: s * X[..., 0] + (1 - s) * X[..., 1]
        nat = np.array([share0(d) for d in ds])[:, None]
        base_nat = T_GRID[(nat * B[..., 0] + (1 - nat) * B[..., 1]).mean(0).argmax()]
        for true in SHARES:
            g = w(B, true).mean(0)
            row = dict(species=sp, true=true, base_t_valshare=base_nat, base=g[T_GRID == base_nat][0],
                       base_oracle_t=T_GRID[g.argmax()], base_oracle=g.max(),
                       fusion_uncorrected=w(F[None], true).mean())
            row.update({f"fusion_assume{a}": w(F[a], true).mean() for a in SHARES})
            sens.append(row)
    est, sens = pd.DataFrame(est), pd.DataFrame(sens)
    pd.set_option("display.width", 250)
    print("estimator check (val subsampled to a known new share):")
    print(est.round(3).to_string(index=False))
    print("\nMAP@5 at the true share (weighted):")
    print(sens.round(4).to_string(index=False))
    est.to_csv(R / f"D_prior_estimator_{tag}.csv", index=False)
    sens.to_csv(R / f"D_prior_sensitivity_{tag}.csv", index=False)

    predict_test(V, src_names, tag + ("_probe" if probe else ""), probe=probe)


def predict_test(V, src_names, tag, out=None, probe=None):
    """Fit on all val splits pooled, predict test, prior-correct to the EM estimate of its new share.
    probe: measured new share of the public test images; both EM estimates are scaled to match it."""
    sources = [parse_source(s) for s in src_names]
    tr, te, _, _ = load()
    fits = {}
    for sp in SPECIES:
        ds = [V[s, sp] for s in SEEDS]
        d = build("test", tr[tr.species == sp], te[te.species == sp], sources)
        (p, pn), = fit_predict(ds, [d], KIND, TT)
        pi0 = np.mean([share0(x) for x in ds])
        fits[sp] = ds, d, p, pn, pi0, em_prior(pn, pi0)
    scale = 1.0
    if probe:
        scale = probe / sum(f[5] * len(f[1]["ids"]) for f in fits.values()) * len(te)
        print(f"probe share {probe}: EM estimates scaled by {scale:.3f}")
    preds = {}
    for sp, (ds, d, p, pn, pi0, pi_em) in fits.items():
        pi_kde = kde_mix(*top1_ref(ds), d["Q"].top1.to_numpy())
        r = rank(d, p, pn, RULE, pi0, pi_em * scale)
        preds.update(zip(d["ids"], r))
        print(f"test {sp}: train share {pi0:.3f} | EM new share {pi_em:.3f} | KDE-mixture {pi_kde:.3f} | "
              f"mean P(new) {pn.mean():.3f} | NEW first {np.mean([x[0] == NEW for x in r]):.1%}, "
              f"NEW in top5 {np.mean([NEW in x for x in r]):.1%}")
        np.savez(R / f"D_test_{sp}_{tag}.npz", pn=pn, p=p, qi=d["P"].qi, j=d["P"].j, names=d["names"],
                 ids=d["ids"], pi0=pi0, pi_em=pi_em, pi_kde=pi_kde)
    write_submission(preds, out or f"submissions/{tag}.csv")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--probe=")]
    probe = [float(a[8:]) for a in sys.argv[1:] if a.startswith("--probe=")]
    main(args or ["miewid"], probe[0] if probe else None)
