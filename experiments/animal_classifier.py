"""Per-animal classifiers for the fusion experiments.

Run from the repository root:

    python experiments/animal_classifier.py --all

The classifier is fitted independently on each validation gallery.  Its
class score is copied to every gallery image belonging to that class, making
the result compatible with ``fusion.build``.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import fusion
from common import NEW_SHARE_V3, SEEDS, feats, map5
from global_lib import t_sqrt, t_wccn


def animal_classifier(kind="lr", C=1.0, balanced=False):
    """Return a fusion source trained on gallery images and animal labels."""
    if kind not in {"lr", "svc"}:
        raise ValueError(f"unknown classifier kind: {kind}")
    if C <= 0:
        raise ValueError("C must be positive")

    def source(split, g, q):
        Zg, Zq = t_wccn(
            feats(g),
            feats(q),
            g,
            d=1024,
            lam=0.3,
            base=t_sqrt,
        )
        labels = g.identity.to_numpy()
        common = dict(C=C, class_weight="balanced" if balanced else None)
        if kind == "lr":
            classifier = LogisticRegression(max_iter=3000, **common)
            classifier.fit(Zg, labels)
            scores = classifier.predict_log_proba(Zq)
        else:
            classifier = LinearSVC(max_iter=5000, **common)
            classifier.fit(Zg, labels)
            scores = classifier.decision_function(Zq)
            if scores.ndim == 1:
                scores = np.column_stack([-scores, scores])

        class_index = {label: i for i, label in enumerate(classifier.classes_)}
        gallery_columns = np.array([class_index[label] for label in labels])
        return scores[:, gallery_columns]

    source.__name__ = f"animal_{kind}_C{C:g}_{'balanced' if balanced else 'plain'}"
    return source


def evaluate_source(source, source_names=None):
    """Evaluate one classifier source alongside cached baseline sources."""
    source_names = source_names or [
        "npz:A_best",
        "pairs:B_rsift:mutual",
        "pairs:B_rsift:inliers",
    ]
    missing = []
    results = Path(__file__).resolve().parents[1] / "results"
    for seed in SEEDS:
        for name in source_names:
            kind, *args = name.split(":")
            if kind == "npz":
                path = results / f"{args[0]}_seed{seed}.npz"
            elif kind == "pairs":
                path = results / f"{args[0]}_seed{seed}.npz"
            else:
                continue
            if not path.exists():
                missing.append(str(path))
    if missing:
        unavailable = "\n".join(dict.fromkeys(missing))
        raise FileNotFoundError(
            "Required score caches are missing:\n"
            f"{unavailable}\n"
            "Use --sources npz:A_pcaw to test with the available cache, or restore "
            "A_best and B_rsift caches from the team."
        )

    fusion.setup([])
    sources = [
        fusion.parse_source(name)
        for name in source_names
    ]
    sources.append(source)
    validation = fusion.splits(sources)
    result = {}
    for species in ("hyena", "leopard"):
        scores = []
        for seed in SEEDS:
            data = validation[seed, species]
            pair, new = fusion.crossfit(data, "lr", True)
            predictions = fusion.rank(
                data,
                pair,
                new,
                "raw",
                fusion.share0(data),
                NEW_SHARE_V3[species],
            )
            scores.append(map5(predictions, data["label"], NEW_SHARE_V3[species]))
        result[species] = np.asarray(scores)
    return result


def report(configs, source_names=None):
    """Print per-seed scores so configurations can be compared without averaging noise."""
    for kind, C, balanced in configs:
        source = animal_classifier(kind, C, balanced)
        result = evaluate_source(source, source_names)
        print(
            f"{source.__name__:35s} "
            f"hyena {result['hyena'].mean():.4f} +/- {result['hyena'].std():.4f} "
            f"{np.round(result['hyena'], 4)}; "
            f"leopard {result['leopard'].mean():.4f} +/- {result['leopard'].std():.4f} "
            f"{np.round(result['leopard'], 4)}",
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="try the roadmap's LR and LinearSVC settings")
    parser.add_argument("--kind", choices=("lr", "svc"), default="lr")
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument(
        "--sources",
        nargs="+",
        default=None,
        help="fusion sources, for example --sources npz:A_pcaw",
    )
    args = parser.parse_args()

    if args.all:
        configs = [
            (kind, C, balanced)
            for kind in ("lr", "svc")
            for C in (0.1, 1.0, 10.0)
            for balanced in (False, True)
        ]
    else:
        configs = [(args.kind, args.C, args.balanced)]
    try:
        report(configs, args.sources)
    except FileNotFoundError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
