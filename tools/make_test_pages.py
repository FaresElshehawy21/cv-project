"""
make_test_pages.py - generates a SMALL SYNTHETIC test set (text pages with
known ground truth + assorted degradations) so you can smoke-test the code
before your real data is ready.

!!  DO NOT SUBMIT THESE AS YOUR DATASET.  The project forbids rendered /
!!  synthetic pages.  This is only for checking that the code runs and for
!!  verifying CER/WER computation against a known ground truth.

Usage:  python tools/make_test_pages.py --output test_data --n 12
"""
import argparse
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tools.add_synthetic_noise import add_gaussian, add_salt_pepper, add_sinusoidal  # noqa: E402
from cvpipeline import save_image  # noqa: E402

SENTENCES = [
    "The library stood at the end of a quiet street, its windows glowing softly in the evening light.",
    "Every morning she walked past the old bookshop and wondered who had written the stories inside.",
    "Computer vision allows machines to extract meaning from images captured by ordinary cameras.",
    "A careful reader notices that the margins of the page are often darker than the centre.",
    "When the light is poor, the characters lose contrast and recognition becomes much harder.",
    "The printing press changed the way knowledge travelled across cities and across centuries.",
    "He closed the book gently, marked his place, and looked out at the rain falling on the roofs.",
    "Noise in an image can come from the sensor, from the paper itself, or from the scanning process.",
]
def render_page(rng, font, w=1400, h=1900):
    img = Image.new("L", (w, h), 240)
    d = ImageDraw.Draw(img)
    x0, y, maxw = 130, 140, w - 260
    paras = [" ".join(rng.sample(SENTENCES, 3)) for _ in range(4)]
    gt = []
    for p in paras:
        line = ""
        out_lines = []
        for word in p.split():
            t = (line + " " + word).strip()
            if d.textlength(t, font=font) > maxw:
                out_lines.append(line)
                line = word
            else:
                line = t
        out_lines.append(line)
        for ln in out_lines:
            d.text((x0, y), ln, fill=25, font=font)
            y += 52
        y += 40
        gt.append(" ".join(out_lines))
    return np.array(img), "\n\n".join(gt)


def shadow(img, strength=0.55):
    h, w = img.shape
    xx = np.linspace(0, 1, w)[None, :]
    yy = np.linspace(0, 1, h)[:, None]
    m = 1 - strength * np.clip(xx * 0.9 + yy * 0.4 - 0.2, 0, 1)
    return np.clip(img * m, 0, 255).astype(np.uint8)


def low_contrast(img, lo=110, hi=185):
    return (lo + (img.astype(np.float32) / 255) * (hi - lo)).astype(np.uint8)


def rotate(img, deg):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1)
    return cv2.warpAffine(img, M, (w, h), borderValue=235)


def perspective(img):
    h, w = img.shape
    corners = np.float32([(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)])
    tilted = np.float32([(0.18 * w, 0.08 * h), (0.88 * w, 0.02 * h),
                         (0.97 * w, 0.91 * h), (0.04 * w, 0.96 * h)])
    transform = cv2.getPerspectiveTransform(corners, tilted)
    return cv2.warpPerspective(img, transform, (w, h), borderValue=70)


KINDS = ["clean", "shadow", "lowcontrast", "skew", "gaussian", "saltpepper",
         "sinusoidal", "shadow_skew", "perspective"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="test_data")
    ap.add_argument("--n", type=int, default=len(KINDS))
    ap.add_argument("--font", help="optional TrueType font path")
    a = ap.parse_args()
    font = ImageFont.truetype(a.font, 34) if a.font else ImageFont.load_default(size=34)
    os.makedirs(os.path.join(a.output, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.output, "ground_truth"), exist_ok=True)
    rng = random.Random(1)
    nrng = np.random.default_rng(1)
    for i in range(a.n):
        kind = KINDS[i % len(KINDS)]
        page, gt = render_page(rng, font)
        if kind == "shadow":
            page = shadow(page)
        elif kind == "lowcontrast":
            page = low_contrast(page)
        elif kind == "skew":
            page = rotate(page, rng.choice([-6, -3, 4, 7]))
        elif kind == "gaussian":
            page = add_gaussian(page, 20, nrng)
        elif kind == "saltpepper":
            page = add_salt_pepper(page, 0.04, nrng)
        elif kind == "sinusoidal":
            page = add_sinusoidal(page, 30, 8, 0)
        elif kind == "shadow_skew":
            page = rotate(shadow(page, 0.6), 5)
        elif kind == "perspective":
            page = perspective(page)
        name = f"test_{i:02d}_{kind}"
        save_image(os.path.join(a.output, "images", name + ".png"), page)
        with open(os.path.join(a.output, "ground_truth", name + ".txt"), "w", encoding="utf-8") as f:
            f.write(gt)
    print(f"wrote {a.n} synthetic TEST pages to {a.output} (not a valid project dataset!)")


if __name__ == "__main__":
    main()
