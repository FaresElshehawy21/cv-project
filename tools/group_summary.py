"""Summarize the OCR metrics by filename group and across the full batch."""

import argparse
from pathlib import Path

import pandas as pd


def source_group(name):
    name = name.lower()
    for prefix in ("docunet", "own_dark", "web", "own"):
        if name.startswith(f"{prefix}_"):
            return prefix
    if name.startswith("whatsapp"):
        return "own_dark"
    if " copy" in name:
        return "docunet"
    return "web"


def summarize(data):
    data = data.assign(group=data["image"].map(source_group))
    for tag in ("raw", "gray", "bin"):
        data[f"{tag}_wf"] = data[f"{tag}_words"] * data[f"{tag}_clean_ratio"]

    summary = pd.concat([data, data.assign(group="ALL")]).groupby("group", sort=False).agg(
        n=("image", "size"),
        raw_conf=("raw_conf", "mean"),
        enh_conf=("gray_conf", "mean"),
        bin_conf=("bin_conf", "mean"),
        raw_wf=("raw_wf", "mean"),
        enh_wf=("gray_wf", "mean"),
        bin_wf=("bin_wf", "mean"),
        median_bright=("median_brightness", "median"),
        illum=("illum_range", "median"),
        skew=("skew_deg", lambda series: series.abs().median()),
    )
    return summary.round(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="batch results.csv")
    path = parser.parse_args().results
    summary = summarize(pd.read_csv(path))
    summary.to_csv(path.with_name("group_summary.csv"))
    print(summary.to_string())


if __name__ == "__main__":
    main()
