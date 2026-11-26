"""Compare V3 fusion training with higher-gallery-density cross-fitting.

The experiment uses WCCN, prototypes, and an animal classifier so both split
types can build the same features without precomputed SIFT caches.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW, NEW_SHARE_V3, SEEDS, V3, load, make_split, map5

TRAIN_SOURCES = ["miewid", "proto", "animal:lr:10:balanced"]
HIGH_DENSITY = dict(new_frac=0.1, query_frac=0.05, encounter_c=0.85)


def build_splits(options):
    sources = [fusion.parse_source(name) for name in TRAIN_SOURCES]
    out = {}
    fractions = {}
    tr = load()[0]
    for seed in SEEDS:
        gallery, query = make_split(seed, **options)
        for species in ("hyena", "leopard"):
            g = gallery[gallery.species == species]
            q = query[query.species == species].reset_index(drop=True)
            out[seed, species] = fusion.build(f"seed{seed}", g, q, sources)
            fractions[seed, species] = len(g) / len(tr[tr.species == species])
    return out, fractions


def main():
    fusion.setup(["K=30"])
    v3, _ = build_splits(V3)
    dense, dense_fractions = build_splits(HIGH_DENSITY)
    rows = []
    for species in ("hyena", "leopard"):
        pi = NEW_SHARE_V3[species]
        for seed in SEEDS:
            target = v3[seed, species]
            heldout = set(target["group"])
            train = []
            seen_ids = set()
            for other_seed in SEEDS:
                d = dense[other_seed, species]
                keep = []
                for identity, image_id in zip(d["group"], d["ids"]):
                    keep.append(identity not in heldout and image_id not in seen_ids)
                    if keep[-1]:
                        seen_ids.add(image_id)
                keep = np.asarray(keep)
                if keep.any():
                    train.append(fusion.subset(d, keep))
            (p, pn), = fusion.fit_predict(train, [target], "lr", True)
            train_new_share = sum((d["label"] == NEW).sum() for d in train) / sum(
                len(d["label"]) for d in train)
            dense_pred = fusion.rank(target, p, pn, "raw", train_new_share, pi)
            dense_score = map5(dense_pred, target["label"], pi)

            base_p, base_pn = fusion.crossfit(target, "lr", True)
            base_pred = fusion.rank(target, base_p, base_pn, "raw", fusion.share0(target), pi)
            base_score = map5(base_pred, target["label"], pi)
            rows.append(dict(seed=seed, species=species, gallery_fraction=dense_fractions[seed, species],
                baseline=base_score, high_density=dense_score, delta=dense_score - base_score,
                train_new_share=train_new_share))
    result = pd.DataFrame(rows)
    print(result.groupby("species").agg(
        baseline=("baseline", "mean"), high_density=("high_density", "mean"), delta=("delta", "mean"),
        positive_seeds=("delta", lambda x: int((x > 0).sum())),
        train_new_share=("train_new_share", "mean")).round(5).to_string())
    print(result.to_string(index=False))
    result.to_csv(fusion.R / "high_density_fusion_v3.csv", index=False)


if __name__ == "__main__":
    main()
