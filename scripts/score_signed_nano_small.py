#!/usr/bin/env python3
"""Score frozen Small and fixed-settings Nano on the same signed videos."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/nano-small-signed-20261130"
SMALL = ROOT / "artifacts/s4-readiness-20261129/current-code-online-all/online-report.json"
FREEZE = ROOT / "artifacts/s4-readiness-20261129/freeze-current-development-pipeline.json"
SOURCE_CONFIG = ROOT / "artifacts/s4-readiness-20261129/effective-config-candidate.json"
LABELS = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
INPUTS = {
    "protocol": ROOT / "docs/nano_small_signed_comparison_protocol_20261130.md",
    "runner": ROOT / "scripts/run_signed_nano_full.py",
    "source_config": SOURCE_CONFIG,
    "nano_checkpoint": ROOT / "checkpoints/nano/checkpoint_best_total.pth",
    "small_checkpoint": ROOT / "checkpoints/small/checkpoint_best_total.pth",
    "release": LABELS / "release-approved.json",
    "reviews": LABELS / "video_reviews.jsonl",
    "manifest": ROOT / "data/processed/gmdcsa24/manifest.json",
    "small_online": SMALL,
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def metrics(rows: list[dict[str, Any]], variant: str, expected: int = 76) -> dict[str, Any]:
    tp = sum(row["truth_fall"] and row[variant]["alert"] for row in rows)
    fp = sum(not row["truth_fall"] and row[variant]["alert"] for row in rows)
    fn = sum(row["truth_fall"] and not row[variant]["alert"] for row in rows)
    tn = sum(not row["truth_fall"] and not row[variant]["alert"] for row in rows)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "videos": len(rows),
        "positive": tp + fn,
        "negative": tn + fp,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
        "specificity": ratio(tn, tn + fp),
        "coverage": ratio(len(rows), expected),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-report", type=Path, default=OUT / "full-76/online-report.json")
    parser.add_argument("--output", type=Path, default=OUT / "score.json")
    args = parser.parse_args()
    lock = read(OUT / "preregistered-inputs.json")
    if sha256(Path(__file__)) != lock["sha256"]["scorer"]:
        raise ValueError("Preregistered scoring code changed")
    for key, path in INPUTS.items():
        if sha256(path) != lock["sha256"][key]:
            raise ValueError(f"Preregistered input changed: {key}")
    release = read(INPUTS["release"])
    small = read(SMALL)
    nano = read(args.nano_report)
    freeze = read(FREEZE)
    if release["status"] != "approved" or len(release["included_video_ids"]) != 76:
        raise ValueError("Expected approved 76-video release")
    if (
        small["status"] != "passed"
        or small["expected_videos"] != 123
        or small["execution_fingerprint"] != freeze["execution_fingerprint"]
    ):
        raise ValueError("Frozen Small run verification failed")
    if nano["status"] != "passed" or nano["expected_videos"] != 76:
        raise ValueError("Complete Nano run required")
    for name, report_key in (
        ("manifest", "manifest_sha256"),
        ("release", "release_sha256"),
        ("source_config", "source_effective_config_sha256"),
        ("nano_checkpoint", "nano_checkpoint_sha256"),
    ):
        if nano[report_key] != lock["sha256"][name]:
            raise ValueError(f"Nano run input mismatch: {name}")
    expected_config = read(SOURCE_CONFIG)
    expected_config["detector"]["model_variant"] = "nano"
    expected_config["detector"]["weights_path"] = str(INPUTS["nano_checkpoint"])
    if nano["effective_config"] != expected_config:
        raise ValueError("Nano changed more than detector variant and checkpoint")
    reviews = {
        row["video_id"]: row
        for line in INPUTS["reviews"].read_text(encoding="utf-8").splitlines()
        if (row := json.loads(line))
    }
    small_by_id = {row["video_id"]: row for row in small["videos"]}
    nano_by_id = {row["video_id"]: row for row in nano["videos"]}
    ids = release["included_video_ids"]
    if len(small_by_id) != 123 or len(nano_by_id) != 76 or set(nano_by_id) != set(ids):
        raise ValueError("Missing or duplicated video IDs")
    rows = []
    for vid in ids:
        review = reviews[vid]
        first = small_by_id[vid]
        second = nano_by_id[vid]
        if (
            review["review_status"] != "reviewed"
            or review["video_decision"] not in {"fall", "not_fall"}
            or first["status"] != "passed"
            or second["status"] != "passed"
            or first["frames"] != second["frames"]
            or second["semantic_unavailable_alerts"]
            or second["five_view_provider_errors"]
        ):
            raise ValueError(f"Technical or label mismatch: {vid}")
        rows.append(
            {
                "video_id": vid,
                "subject_id": review["subject_id"],
                "truth_fall": review["video_decision"] == "fall",
                "small": {
                    "alert": any(item["should_alert"] for item in first["alerts"]),
                    "alert_count": sum(item["should_alert"] for item in first["alerts"]),
                    "event_count": len(first["events"]),
                    "wall_seconds": first["wall_seconds"],
                },
                "nano": {
                    "alert": any(item["should_alert"] for item in second["alerts"]),
                    "alert_count": sum(item["should_alert"] for item in second["alerts"]),
                    "event_count": len(second["events"]),
                    "wall_seconds": second["wall_seconds"],
                },
            }
        )
    if len(rows) != 76 or sum(row["truth_fall"] for row in rows) != 15:
        raise ValueError("Expected 76 videos and 15 positives")
    groups = {variant: metrics(rows, variant) for variant in ("small", "nano")}
    prior = read(ROOT / "artifacts/development-ablation-20261130/video-score.json")
    for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity"):
        if groups["small"][key] != prior["groups"]["full"][key]:
            raise ValueError("Small score differs from signed four-group result")
    by_subject = {
        str(subject): {
            variant: metrics(
                [row for row in rows if row["subject_id"] == subject],
                variant,
                expected=sum(row["subject_id"] == subject for row in rows),
            )
            for variant in ("small", "nano")
        }
        for subject in (1, 2, 3)
    }
    disagreements = [
        {
            "video_id": row["video_id"],
            "subject_id": row["subject_id"],
            "truth_fall": row["truth_fall"],
            "small_alert": row["small"]["alert"],
            "nano_alert": row["nano"]["alert"],
        }
        for row in rows
        if row["small"]["alert"] != row["nano"]["alert"]
    ]
    result = {
        "status": "passed",
        "kind": "signed S1-S3 Small vs Nano full cascade development comparison",
        "formal_independent_test": False,
        "subject_isolated_validation": False,
        "input_sha256": {**lock["sha256"], "nano_report": sha256(args.nano_report)},
        "groups": groups,
        "by_subject": by_subject,
        "disagreements": disagreements,
        "timing": {
            "small_scoped_sum_video_wall_seconds": sum(
                row["small"]["wall_seconds"] for row in rows
            ),
            "nano_scoped_sum_video_wall_seconds": sum(row["nano"]["wall_seconds"] for row in rows),
            "nano_total_run_wall_seconds": nano["wall_seconds"],
            "same_batch": False,
        },
        "gpu": {
            "small_original_device_sampled_peak_used_mib": small["device_sampled_peak_used_mib"],
            "nano_device_sampled_peak_used_mib": nano["device_sampled_peak_used_mib"],
        },
        "per_video": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"groups": groups, "by_subject": by_subject}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
