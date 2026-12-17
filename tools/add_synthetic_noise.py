"""
add_synthetic_noise.py - OPTIONAL helper to add *synthetic* noise to a small
subset of REAL page images (public datasets rarely contain salt & pepper or
sinusoidal noise).

IMPORTANT: anything produced here is synthetic degradation.  State it clearly
in the report (the script writes a manifest CSV you can cite).  Only apply it
to a small fraction of the dataset; never claim it is naturally occurring.

Usage
    python tools/add_synthetic_noise.py --input dataset/raw --output dataset/raw_noisy \
        --types gaussian saltpepper sinusoidal --per-type 5
"""
import argparse
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from cvpipeline import IMG_EXTS, load_image, save_image  # noqa: E402


def add_gaussian(img, sigma=18.0, rng=None):
    rng = rng or np.random.default_rng()
    noisy = img.astype(np.float32) + rng.normal(0, sigma, img.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def add_salt_pepper(img, density=0.03, rng=None):
    rng = rng or np.random.default_rng()
    out = img.copy()
    r = rng.random(img.shape[:2])
    out[r < density / 2] = 0
    out[(r >= density / 2) & (r < density)] = 255
    return out


def add_sinusoidal(img, amplitude=28.0, period=7.0, angle_deg=0.0):
    """Periodic stripes: amplitude in grey levels, period in pixels."""
    h, w = img.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    a = np.deg2rad(angle_deg)
    wave = amplitude * np.sin(2 * np.pi * (xx * np.cos(a) + yy * np.sin(a)) / period)
    out = img.astype(np.float32) + (wave[..., None] if img.ndim == 3 else wave)
    return np.clip(out, 0, 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--types", nargs="+", default=["gaussian", "saltpepper", "sinusoidal"],
                    choices=["gaussian", "saltpepper", "sinusoidal"])
    ap.add_argument("--per-type", type=int, default=5, help="images per noise type")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    picker = random.Random(a.seed)
    rng = np.random.default_rng(a.seed)
    files = sorted(f for f in os.listdir(a.input)
                   if f.lower().endswith(IMG_EXTS) and os.path.isfile(os.path.join(a.input, f)))
    if a.per_type < 1 or len(files) < len(a.types) * a.per_type:
        ap.error("The input must contain enough images for the requested samples per noise type.")
    picker.shuffle(files)
    os.makedirs(a.output, exist_ok=True)
    manifest, i = [], 0
    for t in a.types:
        for f in files[i:i + a.per_type]:
            img = load_image(os.path.join(a.input, f))
            if t == "gaussian":
                out, p = add_gaussian(img, rng=rng), "sigma=18"
            elif t == "saltpepper":
                out, p = add_salt_pepper(img, rng=rng), "density=0.03"
            else:
                per = picker.choice([6, 8, 10])
                angle = picker.choice([0, 90])
                out = add_sinusoidal(img, period=per, angle_deg=angle)
                p = f"amp=28,period={per},angle_deg={angle}"
            name = f"{os.path.splitext(f)[0]}__{t}.png"
            save_image(os.path.join(a.output, name), out)
            manifest.append([name, f, t, p])
        i += a.per_type
    with open(os.path.join(a.output, "synthetic_noise_manifest.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["output_image", "source_image", "synthetic_noise", "parameters"])
        w.writerows(manifest)
    print(f"wrote {len(manifest)} synthetic-noise images + manifest to {a.output}")


if __name__ == "__main__":
    main()
