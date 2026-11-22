"""Report figures -> report/figures/fig{1..4}_*.png. Figs 1-2 use the data, figs 3-4 logged validation numbers."""
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import NEW, SEEDS, V3, feats, load, make_split

OUT = ROOT / "report" / "figures"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"  # colour-blind safe
SPECIES = ("hyena", "leopard")
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.edgecolor": "#52514e", "text.color": "#0b0b0b", "axes.labelcolor": "#0b0b0b"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


def fig1_images_per_identity():
    tr = load()[0]
    edges = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10**4)]
    labels = ["1", "2", "3-5", "6-10", "11-20", "21-50", ">50"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, sp in zip(axes, SPECIES):
        c = tr[tr.species == sp].identity.value_counts()
        n = [((c >= a) & (c <= b)).sum() for a, b in edges]
        bars = ax.bar(labels, n, color=BLUE, width=0.7)
        ax.bar_label(bars, fontsize=8, color="#52514e")
        ax.set_title(f"{sp}: {len(c)} identities, {c.sum():,} images, median {c.median():.0f}/id, max {c.max()}",
                     fontsize=9)
        ax.set_xlabel("training images per identity")
    axes[0].set_ylabel("number of identities")
    save(fig, "fig1_images_per_identity.png")


def top1(q, g):
    n = lambda A: A / np.linalg.norm(A, axis=1, keepdims=True)
    return (n(feats(q)) @ n(feats(g)).T).max(1)


def fig2_top1_cosine():
    tr, te, _, _ = load()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    bins = np.linspace(0.1, 1.0, 46)
    for ax, sp in zip(axes, SPECIES):
        kn, nw = [], []
        for seed in SEEDS:
            gal, qry = make_split(seed, **V3)
            g, q = gal[gal.species == sp], qry[qry.species == sp]
            s = top1(q, g)
            kn.append(s[(q.label != NEW).to_numpy()])
            nw.append(s[(q.label == NEW).to_numpy()])
        t = top1(te[te.species == sp], tr[tr.species == sp])
        for x, col, lab in ((np.concatenate(kn), BLUE, "val known (V3, 5 seeds)"),
                            (np.concatenate(nw), ORANGE, "val new (V3, 5 seeds)"),
                            (t, AQUA, "test (unlabelled)")):
            ax.hist(x, bins, density=True, histtype="step", linewidth=2, color=col, label=lab)
        ax.set_title(sp, fontsize=10)
        ax.set_xlabel("top-1 MiewID cosine to the gallery")
    axes[0].set_ylabel("density")
    axes[1].legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "fig2_top1_cosine.png")


# V3 val MAP@5 (new share 0.33) over 5 seeds: name, hyena mean, std, leopard mean, std
ABLATION = [
    ("Baseline: MiewID cosine + threshold", 0.834, 0.006, 0.797, 0.016),
    ("A (WCCN) cosine + threshold", 0.864, 0.007, 0.821, 0.017),
    ("A + w*log1p(SIFT) blend + threshold", 0.868, 0.007, 0.850, 0.011),
    ("LR fusion: A", 0.872, 0.007, 0.830, 0.014),
    ("LR fusion: A + test-test", 0.882, 0.007, 0.833, 0.015),
    ("LR fusion: A + B (SIFT)", 0.876, 0.008, 0.857, 0.011),
    ("LR fusion: A + B + test-test (final)", 0.886, 0.010, 0.860, 0.013),
]


def fig3_ablation():
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(ABLATION))[::-1]
    for k, (sp, col, off) in enumerate((("hyena", BLUE, 0.15), ("leopard", ORANGE, -0.15))):
        m = [r[1 + 2 * k] for r in ABLATION]
        s = [r[2 + 2 * k] for r in ABLATION]
        ax.errorbar(m, y + off, xerr=s, fmt="o", ms=6, color=col, ecolor=col, elinewidth=1.5, capsize=3, label=sp)
    ax.set_yticks(y, [r[0] for r in ABLATION])
    ax.set_xlabel("validation MAP@5 (V3, mean ± std over 5 seeds)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    save(fig, "fig3_ablation.png")


# share of the final model's weighted val MAP@5 loss per error type: category, hyena, leopard
LOSS = [
    ("known: true id ranked 2-5 behind NEW", 0.35, 0.32),
    ("known: true id not in top-15 candidates", 0.19, 0.38),
    ("known: in candidates, not in top 5", 0.20, 0.15),
    ("new: NEW ranked 2-5", 0.15, 0.11),
    ("known: wrong id ranked first", 0.09, 0.05),
    ("new: NEW missing from top 5", 0.02, 0.00),
]


def fig4_loss_breakdown():
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(LOSS))[::-1]
    h = 0.36
    for k, (sp, col, off) in enumerate((("hyena", BLUE, h / 2 + 0.01), ("leopard", ORANGE, -h / 2 - 0.01))):
        v = [r[1 + k] * 100 for r in LOSS]
        bars = ax.barh(y + off, v, height=h, color=col, label=sp)
        ax.bar_label(bars, fmt="%.0f%%", fontsize=8, padding=2, color="#52514e")
    ax.set_yticks(y, [r[0] for r in LOSS])
    ax.set_xlabel("share of the weighted MAP@5 loss (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    save(fig, "fig4_loss_breakdown.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_images_per_identity()
    fig2_top1_cosine()
    fig3_ablation()
    fig4_loss_breakdown()
