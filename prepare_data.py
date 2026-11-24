"""Repack the SIFT folders that Kaggle unzips back into single .npz files."""
import os
import zipfile
from pathlib import Path

D = Path(__file__).parent / "data" / "reid_student_data_main"

for split in ("train", "test"):
    dst = D / f"sift_features_{split}.npz"
    if dst.is_file() and zipfile.is_zipfile(dst):
        print("ok:", dst)
        continue
    # Kaggle unzips to a folder with the .npz name, next to the csv files or one level up
    src = next(p for p in (dst, D.parent / dst.name) if p.is_dir())
    if src == dst:
        src = src.rename(src.with_name(src.name + "_unpacked"))
    tmp = dst.with_name(dst.name + ".tmp")
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(src.glob("*.npy")):
                z.write(f, f.name)
        if not zipfile.is_zipfile(tmp):
            raise OSError(f"failed to create a valid SIFT archive: {tmp}")
        os.replace(tmp, dst)
    finally:
        if tmp.exists():
            tmp.unlink()
    print("wrote:", dst)
