"""Fit round-two self-training features and write a test submission."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW, SEEDS, V3, load, make_split, write_submission
from self_train import SOURCES, add_round1, crossfit_round1, query_cos


def main(src_names, probe, out):
    src_names, tag = fusion.setup(src_names)
    validation = pd.read_pickle(fusion.R / f"D_val_{tag}.pkl")["V"]
    sources = [fusion.parse_source(name) for name in src_names]
    train_images, test_images, _, _ = load()
    predictions = {}
    fits = {}

    for species in fusion.SPECIES:
        train = [validation[seed, species] for seed in SEEDS]
        augmented_train = []
        for seed, d in zip(SEEDS, train):
            gallery, queries = make_split(seed, **V3)
            gallery = gallery[gallery.species == species]
            queries = queries[queries.species == species].reset_index(drop=True)
            augmented_train.append(crossfit_round1(d, query_cos(gallery, queries)))

        gallery = train_images[train_images.species == species]
        queries = test_images[test_images.species == species].reset_index(drop=True)
        test = fusion.build("test", gallery, queries, sources)
        Cw = query_cos(gallery, queries)
        (p1, pn1), = fusion.fit_predict(train, [test], "lr", True)
        test = add_round1(test, Cw, p1, pn1)
        (p, pn), = fusion.fit_predict(augmented_train, [test], "lr", True)
        pi0 = float(np.mean([fusion.share0(d) for d in augmented_train]))
        pi_em = fusion.em_prior(pn, pi0)
        fits[species] = test, p, pn, pi0, pi_em

    scale = probe / sum(fit[4] * len(fit[0]["ids"]) for fit in fits.values()) * len(test_images)
    print(f"probe share {probe}: round-two EM estimates scaled by {scale:.3f}")
    for species, (d, p, pn, pi0, pi_em) in fits.items():
        ranked = fusion.rank(d, p, pn, "raw", pi0, pi_em * scale)
        predictions.update(zip(d["ids"], ranked))
        print(f"test {species}: train share {pi0:.3f} | EM new share {pi_em:.3f} | "
              f"mean P(new) {pn.mean():.3f} | NEW first "
              f"{np.mean([row[0] == NEW for row in ranked]):.1%}")

    write_submission(predictions, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", nargs="*")
    parser.add_argument("--probe", type=float, default=0.31113)
    parser.add_argument("--out", default="submissions/round2_submission.csv")
    args = parser.parse_args()
    main(args.sources or ["K=30", *SOURCES], args.probe, args.out)
