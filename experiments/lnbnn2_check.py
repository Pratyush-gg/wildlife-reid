"""Gallery-only LNBNN (lnbnn.gallery_job) for leopards, then the sub08 pipeline with it, validated against sub08.

python experiments/lnbnn2_check.py [--workers 3]
"""
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")

import fusion
import fusion_tune as ft
import submission as s8
from lnbnn import SPLITS, gallery_job


def main():
    a = ft.args()
    t0 = time.time()
    todo = [("lnbnn2", "leopard", s) for s in SPLITS if not (fusion.R / f"B_lnbnn2_leopard_{s}.npz").exists()]
    ft.schedule(todo, {"lnbnn2": gallery_job}, lambda job, out, free: print(
        f"LNBNN2 {out[1]}: {out[3]} query keypoints with fewer than 21 neighbours "
        f"({(time.time() - t0) / 60:.0f} min, {free:.1f} GB free)", flush=True) or [], a, heavy=("lnbnn2",))
    fusion.setup(["K=30"])
    V = s8.val_features(workers=a.workers, prefix="B_lnbnn2", species=["leopard"])
    print(f"features built ({(time.time() - t0) / 60:.0f} min)", flush=True)
    s8.validate(V, s8.SUB08, "sub08")
    print(f"elapsed {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
