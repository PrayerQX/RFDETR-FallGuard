#!/usr/bin/env python3
"""Plot the signed four-stage video comparison without mixing test scopes."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "artifacts/final-delivery-20261130/tables/video_results.csv"
OUTPUT = ROOT / "artifacts/final-delivery-20261130/figures"
ARMS = ("detector_only", "detector_tracking", "temporal", "full")
LABELS = ("Detection", "Detection + tracking", "Temporal", "Full cascade")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        candidates = list(csv.DictReader(stream))
    rows = {row["arm"]: row for row in candidates if row["study"] == "four_stage_development"}
    if set(rows) != set(ARMS) or any(row["videos"] != "76" for row in rows.values()):
        raise ValueError("Expected the signed 76-video four-stage data")
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError("Figure output must be new or empty")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    f1 = [float(rows[name]["f1"]) * 100 for name in ARMS]
    false_positives = [int(rows[name]["fp"]) for name in ARMS]
    positions = list(range(4))
    colors = ["#53748b", "#53748b", "#53748b", "#087f5b"]
    hatches = ["//", "//", "//", ""]
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#555555",
            "axes.labelcolor": "#222222",
            "text.color": "#222222",
            "xtick.color": "#333333",
            "ytick.color": "#333333",
            "pdf.fonttype": 42,
        }
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.5), layout="constrained")
        for ax, values, limit, title, suffix in (
            (axes[0], f1, 100, "Video-level F1", "%"),
            (axes[1], false_positives, 50, "False-positive videos", ""),
        ):
            bars = ax.barh(positions, values, color=colors, edgecolor="#263238", linewidth=0.6)
            for bar, hatch, value in zip(bars, hatches, values, strict=True):
                bar.set_hatch(hatch)
                ax.text(
                    value + limit * 0.015,
                    bar.get_y() + bar.get_height() / 2,
                    f"{value:.1f}{suffix}" if suffix else str(value),
                    va="center",
                    fontsize=8.5,
                )
            ax.set_yticks(positions, LABELS)
            ax.invert_yaxis()
            ax.set_xlim(0, limit * 1.16)
            ax.set_xlabel("Percent of videos" if suffix else "Video count")
            ax.set_title(title, loc="left", fontweight="bold")
            ax.grid(axis="x", alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle("Signed S1-S3 development scope: 76 videos (15 fall, 61 nonfall)")
        fig.savefig(OUTPUT / "four-stage-video-comparison.pdf", facecolor="white")
        fig.savefig(OUTPUT / "four-stage-video-comparison.png", dpi=300, facecolor="white")
        plt.close(fig)
    manifest = {
        "kind": "PROVISIONAL_SCIENTIFIC_FIGURE",
        "source": str(SOURCE),
        "source_sha256": sha256(SOURCE),
        "scope": "signed S1-S3 76-video development comparison",
        "transformations": ["F1 proportion multiplied by 100", "FP counts shown unchanged"],
        "uncertainty": "No interval estimated; descriptive finite-sample values only",
        "missing_data": "none in selected four-group rows",
        "publisher_requirements": "not supplied; figure size is provisional",
        "alt_text": (
            "Two horizontal bar panels compare four stages on 76 signed development videos. "
            "Video F1 is 55.6%, 57.7%, 41.1%, and 88.2% from detection to full cascade; "
            "false-positive counts are 24, 22, 43, and 4."
        ),
        "outputs": {
            name: sha256(OUTPUT / name)
            for name in ("four-stage-video-comparison.pdf", "four-stage-video-comparison.png")
        },
    }
    (OUTPUT / "figure-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps({"status": "passed", "outputs": list(manifest["outputs"])}, ensure_ascii=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
