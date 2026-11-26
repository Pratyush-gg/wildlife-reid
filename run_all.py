"""Build the best measured validation model's test submission from the raw data.

Steps: checks -> global -> sift_pack -> sift -> sift_wide -> fusion -> prior -> round2 -> final (validate).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SPLITS = [f"seed{s}" for s in range(5)] + ["test"]
SOURCES = ["K=30", "npz:A_best", "pairs:B_rsift_wide:mutual", "pairs:B_rsift_wide:inliers",
           "proto", "animal:lr:10:balanced"]  # sub06, the best measured model
TAG = "D3_" + "_".join(s.replace(":", "-").replace("=", "") for s in SOURCES)
BASE_SUBMISSION = f"submissions/{TAG}_probe.csv"
SUBMISSION = f"submissions/{TAG}_round2_probe.csv"
FINAL = "submissions/final_submission.csv"

# name: (commands, outputs that make the step skippable with --from-cache)
STEPS = {
    "checks": ([[PY, "src/common.py"], [PY, "src/eda.py"]], []),
    "global": ([[PY, "src/global_best.py", "A_best"]], [f"results/A_best_{s}.npz" for s in SPLITS]),
    "sift_pack": ([[PY, "src/sift_match.py"]], [f"results/B_packed/{f}.npy" for f in ("desc", "xy", "off", "ids")]),
    # reuses results/B_rsift_paircache.npz if present
    "sift": ([[PY, "src/sift_run.py"]], [f"results/B_rsift_{s}.npz" for s in SPLITS]),
    "sift_wide": ([[PY, "experiments/sift_wide.py", "--workers", "4"]],
                  [f"results/B_rsift_wide_{s}.npz" for s in SPLITS]),
    "fusion": ([[PY, "src/fusion.py", *SOURCES]], [f"results/D_val_{TAG}.pkl"]),
    "prior": ([[PY, "src/fusion_prior.py", *SOURCES, "--probe=0.31113"]], [BASE_SUBMISSION]),
    "round2": ([[PY, "experiments/self_train_submission.py", "--probe=0.31113",
                 f"--out={SUBMISSION}", *SOURCES]], [SUBMISSION]),
    "final": ([], []),  # always runs (seconds)
}


def final(src=SUBMISSION, out=FINAL):
    """Re-validate the CSV with common.write_submission and summarise it."""
    sys.path.insert(0, str(ROOT / "src"))
    import pandas as pd
    from common import NEW, load, write_submission
    df = pd.read_csv(ROOT / src)
    preds = dict(zip(df.id, df.predictions.str.split()))
    write_submission(preds, ROOT / out)
    te = load()[1]
    for sp, g in te.groupby("species"):
        print(f"  {sp}: {len(g)} rows, NEW first for {sum(preds[i][0] == NEW for i in g.id) / len(g):.1%}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from-cache", action="store_true", help="skip steps whose outputs all exist")
    ap.add_argument("--step", action="append", choices=list(STEPS), help="run only this step (repeatable)")
    ap.add_argument("--dry-run", action="store_true", help="print commands, run nothing")
    a = ap.parse_args()

    for name in a.step or STEPS:
        cmds, outs = STEPS[name]
        have = bool(outs) and all((ROOT / o).exists() for o in outs)
        status = "outputs present" if have else ("no outputs" if not outs else "outputs missing")
        if a.dry_run:
            scripts = [c[1] for c in cmds]
            missing = [s for s in scripts if not (ROOT / s).exists()]
            assert not missing, f"missing scripts: {missing}"
            print(f"[{name}] ({status}{', would skip' if a.from_cache and have else ''})")
            for c in cmds:
                print("   ", " ".join(["python", *c[1:]]))
            if name == "final":
                print(f"    validate {SUBMISSION} with common.write_submission -> {FINAL}")
            continue
        if a.from_cache and have:
            print(f"[{name}] skipped (outputs exist)")
            continue
        print(f"[{name}] start", flush=True)
        t = time.time()
        for c in cmds:
            subprocess.run(c, cwd=ROOT, check=True)
        if name == "final":
            final()
        print(f"[{name}] done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
