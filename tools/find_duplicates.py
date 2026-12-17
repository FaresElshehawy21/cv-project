"""Find visually similar files using a difference hash.

Usage:
  python tools/find_duplicates.py --input dataset/raw/original
  python tools/find_duplicates.py --input dataset/raw/original --move dataset/duplicates

Writes duplicates.csv (image, group, keep) next to the input folder's parent.
Without --move nothing is touched. With --move, every image marked keep=no is
moved to the given folder (one image per group stays in the dataset).
Different viewpoints of the same page can exceed the hash threshold.
"""
import argparse
import csv
import shutil
from pathlib import Path
import numpy as np
from PIL import Image

EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def dhash(path, size=16):
    with Image.open(path) as image:
        resized = image.convert("L").resize((size + 1, size), Image.Resampling.BILINEAR)
    a = np.asarray(resized, dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--thresh", type=int, default=20,
                    help="max differing bits (of 256) to flag two files as visually similar")
    ap.add_argument("--move", default=None)
    args = ap.parse_args()

    files = sorted(p for p in Path(args.input).iterdir() if p.is_file() and p.suffix.lower() in EXT)
    hashes = [dhash(p) for p in files]

    group = [-1] * len(files)
    g = 0
    for i in range(len(files)):
        if group[i] != -1:
            continue
        group[i] = g
        for j in range(i + 1, len(files)):
            if group[j] == -1 and np.count_nonzero(hashes[i] != hashes[j]) <= args.thresh:
                group[j] = g
        g += 1

    seen, rows = set(), []
    for f, gi in zip(files, group):
        keep = "yes" if gi not in seen else "no"
        seen.add(gi)
        rows.append((f.name, gi, keep))

    out = Path(args.input).parent / "duplicates.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "group", "keep"])
        w.writerows(rows)

    sizes = {}
    for _, gi, _ in rows:
        sizes[gi] = sizes.get(gi, 0) + 1
    dup_groups = {k: v for k, v in sizes.items() if v > 1}
    n_extra = sum(v - 1 for v in dup_groups.values())
    print(f"{len(files)} images -> {len(sizes)} visual hash groups "
          f"({len(dup_groups)} groups with duplicates, {n_extra} extra copies)")
    print(f"Wrote {out}")

    if args.move:
        dst = Path(args.move)
        candidates = [name for name, _, keep in rows if keep == "no"]
        if any((dst / name).exists() for name in candidates):
            ap.error("The destination already contains one or more files selected for moving.")
        dst.mkdir(parents=True, exist_ok=True)
        for name in candidates:
            shutil.move(str(Path(args.input) / name), str(dst / name))
        print(f"Moved {n_extra} duplicates to {dst}")


if __name__ == "__main__":
    main()
