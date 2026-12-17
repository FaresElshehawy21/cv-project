"""Enhance a folder of pages and compare OCR on the raw, grayscale and binary images."""

from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from statistics import mean

import cv2
import numpy as np
from tqdm import tqdm

from cvpipeline import Config, IMG_EXTS, check_ocr, evaluate_image, save_image

OCR_VARIANTS = {"raw": "raw", "gray": "enhanced", "bin": "binary"}


def side_by_side(original, enhanced, binary, height=900):
    panels = []
    for image, title in zip((original, enhanced, binary), ("ORIGINAL", "ENHANCED", "BINARY")):
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        width = max(1, round(image.shape[1] * height / image.shape[0]))
        image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(image, title, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3, cv2.LINE_AA)
        panels.append(cv2.copyMakeBorder(image, 0, 0, 0, 8, cv2.BORDER_CONSTANT, value=(128,) * 3))
    return np.hstack(panels)


def process_page(path, *, output, truth_dir, config):
    try:
        truth_path = truth_dir / f"{path.stem}.txt" if truth_dir else None
        truth = truth_path.read_text(encoding="utf-8-sig") if truth_path and truth_path.is_file() else None
        evaluation = evaluate_image(path, config, truth)
        result = evaluation["result"]

        save_image(output / "enhanced_gray" / f"{path.stem}.png", result.enhanced)
        save_image(output / "binary" / f"{path.stem}.png", result.binary)
        comparison = side_by_side(evaluation["original"], result.enhanced, result.binary)
        save_image(output / "comparisons" / f"{path.stem}.jpg", comparison, (cv2.IMWRITE_JPEG_QUALITY, 85))

        diagnostics = result.diagnostics
        row = {"image": path.name}
        for key, decimals in (
            ("width", 0), ("height", 0), ("median_brightness", 1), ("contrast_range", 1),
            ("illum_range", 3), ("noise_sigma", 2), ("impulse_ratio", 4), ("skew_deg", 2),
        ):
            row[key] = round(diagnostics[key], decimals)
        row["periodic_sharpness"] = round(diagnostics["periodic_score"], 1)
        row["steps_applied"] = "|".join(result.applied)

        for tag, label in OCR_VARIANTS.items():
            ocr = evaluation[f"{tag}_ocr"]
            (output / "ocr_text" / f"{path.stem}_{label}.txt").write_text(ocr["text"], encoding="utf-8")
            row[f"{tag}_conf"] = round(ocr["mean_conf"], 1)
            row[f"{tag}_words"] = ocr["n_words"]
            row[f"{tag}_clean_ratio"] = round(ocr["clean_word_ratio"], 3)
            for metric in ("cer", "wer"):
                if truth is not None:
                    variant = "binary" if tag == "bin" else tag
                    row[f"{metric}_{variant}"] = round(evaluation[metric][variant], 4)

        symptoms = {"image": path.name, **diagnostics}
        symptoms["n_periodic"] = len(symptoms.pop("periodic_peaks"))
        steps = [{"image": path.name, **vars(step)} for step in result.steps]
        return row, symptoms, steps, None
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        return None, None, [], {"image": path.name, "error": str(error)}


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def configure_worker():
    cv2.setNumThreads(1)
    os.environ.setdefault("OMP_THREAD_LIMIT", "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/real"), help="a new or empty run folder")
    parser.add_argument("--gt", type=Path, help="folder with matching ground-truth .txt files")
    parser.add_argument("--lang", default="eng", help="installed Tesseract language code")
    parser.add_argument("--psm", default="auto", help="Tesseract segmentation mode or auto")
    parser.add_argument("--limit", type=int, default=0, help="maximum number of images, or 0 for all")
    parser.add_argument("--workers", type=int, default=1, help="concurrent page workers")
    parser.add_argument("--auto-rotate", action="store_true", help="enable OCR-based orientation detection")
    args = parser.parse_args()

    if not args.input.is_dir() or (args.gt and not args.gt.is_dir()):
        parser.error("Input and ground-truth paths must be existing directories.")
    if args.limit < 0 or args.workers < 1:
        parser.error("--limit must be nonnegative and --workers at least 1.")
    if args.psm != "auto" and args.psm not in {str(mode) for mode in range(3, 14)}:
        parser.error("--psm must be auto or a text-producing Tesseract mode (3 to 13).")
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("Choose a new or empty output folder so results from different runs cannot mix.")

    paths = sorted(path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in IMG_EXTS)
    paths = paths[:args.limit] if args.limit else paths
    if not paths:
        parser.error(f"No supported page images found in {args.input}.")
    if len({path.stem.casefold() for path in paths}) != len(paths):
        parser.error("Input image stems must be unique to avoid overwriting outputs.")

    configure_worker()
    try:
        check_ocr(args.lang)
    except RuntimeError as error:
        parser.error(str(error))

    config = Config(lang=args.lang, psm=args.psm if args.psm == "auto" else int(args.psm),
                    orientation_check=args.auto_rotate)
    for name in ("enhanced_gray", "binary", "comparisons", "ocr_text"):
        (args.output / name).mkdir(parents=True)

    process = partial(process_page, output=args.output, truth_dir=args.gt, config=config)
    if args.workers == 1:
        outcomes = list(tqdm(map(process, paths), total=len(paths), unit="page"))
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=configure_worker) as executor:
            outcomes = list(tqdm(executor.map(process, paths), total=len(paths), unit="page"))

    rows = [row for row, _, _, _ in outcomes if row is not None]
    if rows:
        write_csv(args.output / "results.csv", rows)
        write_csv(args.output / "symptoms.csv", [symptoms for _, symptoms, _, _ in outcomes if symptoms is not None])
        write_csv(args.output / "steps.csv", [step for _, _, steps, _ in outcomes for step in steps])
        print(f"Processed {len(rows)} pages. Results saved to {args.output / 'results.csv'}.")
        for label, field in (("Mean OCR confidence", "conf"), ("Mean words found", "words")):
            values = [f"{name} {mean(row[f'{tag}_{field}'] for row in rows):.1f}"
                      for tag, name in OCR_VARIANTS.items()]
            print(f"{label}: " + " | ".join(values))
        print(f"Matched ground truth for {sum('cer_raw' in row for row in rows)} pages.")

    errors = [error for _, _, _, error in outcomes if error is not None]
    if errors:
        write_csv(args.output / "errors.csv", errors)
        raise SystemExit(f"{len(errors)} pages failed. See {args.output / 'errors.csv'}.")


if __name__ == "__main__":
    main()
