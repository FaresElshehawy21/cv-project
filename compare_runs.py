"""
compare_runs.py - compare two batch runs (e.g. the first run vs the new run).

    python compare_runs.py --old outputs/real --new rerun/real --out comparison

For every image present in both runs it reports the change in OCR confidence,
number of well-formed words (and CER/WER if ground truth was used), and which
pipeline steps changed.  It also writes side-by-side images (OLD enhanced | NEW
enhanced) for every image whose steps or results changed noticeably.

Outputs (inside --out)
    comparison.csv      one row per image
    side_by_side/       old-vs-new enhanced images for the changed pages
"""
import argparse
import os

import cv2
import numpy as np
import pandas as pd

from cvpipeline import load_image, save_image


def good_words(df, tag):
    return df[f"{tag}_words"] * df[f"{tag}_clean_ratio"]


def load(run_dir):
    p = os.path.join(run_dir, "results.csv")
    if not os.path.exists(p):
        raise SystemExit(f"results.csv not found in '{run_dir}'. Run batch_run.py with --output {run_dir} first.")
    df = pd.read_csv(p)
    df["good_raw"] = good_words(df, "raw")
    df["good_gray"] = good_words(df, "gray")
    df["good_bin"] = good_words(df, "bin")
    return df


def panel(path, title, h=800):
    try:
        im = load_image(path)
    except (FileNotFoundError, ValueError):
        im = np.full((h, h // 2, 3), 200, np.uint8)
    s = h / im.shape[0]
    im = cv2.resize(im, (max(1, int(im.shape[1] * s)), h), interpolation=cv2.INTER_AREA)
    cv2.putText(im, title, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 3, cv2.LINE_AA)
    return cv2.copyMakeBorder(im, 0, 0, 0, 8, cv2.BORDER_CONSTANT, value=(128, 128, 128))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True, help="folder of the previous run (contains results.csv)")
    ap.add_argument("--new", required=True, help="folder of the new run")
    ap.add_argument("--out", default="compare_old_vs_new")
    ap.add_argument("--min-change", type=float, default=50, help="well-formed-word change that counts as notable")
    a = ap.parse_args()

    old, new = load(a.old), load(a.new)
    m = old.merge(new, on="image", suffixes=("_old", "_new"), validate="one_to_one")
    if m.empty:
        raise SystemExit("No image names in common between the two runs.")

    m["d_conf"] = m.gray_conf_new - m.gray_conf_old
    m["d_good_words"] = m.good_gray_new - m.good_gray_old
    m["steps_changed"] = m.steps_applied_old != m.steps_applied_new
    cols = ["image", "steps_applied_old", "steps_applied_new", "steps_changed",
            "gray_conf_old", "gray_conf_new", "d_conf",
            "good_gray_old", "good_gray_new", "d_good_words"]
    for k in ("cer", "wer"):
        if f"{k}_gray_old" in m and f"{k}_gray_new" in m:
            m[f"d_{k}"] = m[f"{k}_gray_new"] - m[f"{k}_gray_old"]
            cols += [f"{k}_gray_old", f"{k}_gray_new", f"d_{k}"]
    os.makedirs(a.out, exist_ok=True)
    m[cols].round(3).to_csv(os.path.join(a.out, "comparison.csv"), index=False)

    only_old = sorted(set(old.image) - set(new.image))
    only_new = sorted(set(new.image) - set(old.image))
    print(f"images compared: {len(m)}  (only in old: {len(only_old)}, only in new: {len(only_new)})")
    print(f"steps changed on : {int(m.steps_changed.sum())} images")
    print(f"mean enhanced confidence : old {m.gray_conf_old.mean():.1f} -> new {m.gray_conf_new.mean():.1f}")
    print(f"mean well-formed words   : old {m.good_gray_old.mean():.0f} -> new {m.good_gray_new.mean():.0f}")
    print(f"raw baseline (should match): old {m.raw_conf_old.mean():.1f} | new {m.raw_conf_new.mean():.1f}")
    if "d_cer" in m:
        print(f"mean CER (enhanced)      : old {m.cer_gray_old.mean():.3f} -> new {m.cer_gray_new.mean():.3f}")
        print(f"mean WER (enhanced)      : old {m.wer_gray_old.mean():.3f} -> new {m.wer_gray_new.mean():.3f}")
    better = (m.d_good_words > a.min_change).sum()
    worse = (m.d_good_words < -a.min_change).sum()
    print(f"notable change (> {a.min_change:.0f} well-formed words): {better} better, {worse} worse")

    pick = m[m.steps_changed | (m.d_good_words.abs() > a.min_change)]
    sbs = os.path.join(a.out, "side_by_side")
    os.makedirs(sbs, exist_ok=True)
    for _, r in pick.iterrows():
        n = os.path.splitext(r.image)[0] + ".png"
        img = np.hstack([panel(os.path.join(a.old, "enhanced_gray", n), "OLD"),
                         panel(os.path.join(a.new, "enhanced_gray", n), "NEW")])
        save_image(os.path.join(sbs, os.path.splitext(r.image)[0] + ".jpg"), img, (cv2.IMWRITE_JPEG_QUALITY, 85))
    print(f"wrote {len(pick)} side-by-side images + comparison.csv to {a.out}")


if __name__ == "__main__":
    main()
