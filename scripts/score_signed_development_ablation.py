#!/usr/bin/env python3
"""Score preregistered video-level comparisons on the signed S1-S3 scope."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/development-ablation-20261130"
LABELS = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
FULL = ROOT / "artifacts/s4-readiness-20261129/current-code-online-all/online-report.json"
FREEZE = ROOT / "artifacts/s4-readiness-20261129/freeze-current-development-pipeline.json"
INPUTS = {
    "protocol": ROOT / "docs/development_ablation_protocol_20261130.md",
    "runner": ROOT / "scripts/run_signed_development_ablation.py",
    "release": LABELS / "release-approved.json",
    "label_reviews": LABELS / "video_reviews.jsonl",
    "full_online_report": FULL,
    "freeze": FREEZE,
}
GROUPS = ("detector_only", "detector_tracking", "temporal", "full")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def metrics(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    tp = sum(row["truth_fall"] and row["decisions"][group] for row in rows)
    fp = sum(not row["truth_fall"] and row["decisions"][group] for row in rows)
    fn = sum(row["truth_fall"] and not row["decisions"][group] for row in rows)
    tn = sum(not row["truth_fall"] and not row["decisions"][group] for row in rows)
    precision = ratio(tp, tp + fp)
    recall = ratio(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "coverage": ratio(len(rows), 76),
    }


def paired_changes(rows: list[dict[str, Any]], group: str) -> dict[str, Any]:
    improved = []
    worsened = []
    for row in rows:
        baseline_correct = row["decisions"][group] == row["truth_fall"]
        full_correct = row["decisions"]["full"] == row["truth_fall"]
        if full_correct and not baseline_correct:
            improved.append(row["video_id"])
        elif baseline_correct and not full_correct:
            worsened.append(row["video_id"])
    return {
        "full_correct_baseline_wrong": improved,
        "baseline_correct_full_wrong": worsened,
        "net_full_gain": len(improved) - len(worsened),
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation-report", type=Path, default=BASE / "full-76/online-report.json")
    parser.add_argument("--output", type=Path, default=BASE / "video-score.json")
    args = parser.parse_args()
    lock = read(BASE / "preregistered-inputs.json")
    for key, path in INPUTS.items():
        if sha256(path) != lock["sha256"][key]:
            raise ValueError(f"Preregistered input changed: {key}")
    release = read(INPUTS["release"])
    if release["status"] != "approved" or len(release["included_video_ids"]) != 76:
        raise ValueError("Expected approved 76-video release")
    reviews = {
        item["video_id"]: item
        for line in INPUTS["label_reviews"].read_text(encoding="utf-8").splitlines()
        if (item := json.loads(line))
    }
    truth = {}
    for vid in release["included_video_ids"]:
        review = reviews[vid]
        if review["review_status"] != "reviewed" or review["video_decision"] not in {
            "fall",
            "not_fall",
        }:
            raise ValueError(f"Unreviewed or uncertain signed video: {vid}")
        truth[vid] = review["video_decision"] == "fall"
    if sum(truth.values()) != 15:
        raise ValueError("Expected 15 signed positive videos")

    ablation = read(args.ablation_report)
    full = read(FULL)
    freeze = read(FREEZE)
    if ablation["status"] != "passed" or ablation["expected_videos"] != 76:
        raise ValueError("Complete 76-video ablation run required")
    if full["status"] != "passed" or full["expected_videos"] != 123:
        raise ValueError("Frozen full run must cover 123 videos")
    if full["execution_fingerprint"] != freeze["execution_fingerprint"]:
        raise ValueError("Full run implementation fingerprint mismatch")
    if ablation["release_sha256"] != sha256(INPUTS["release"]):
        raise ValueError("Ablation run release hash mismatch")
    if ablation["runner_fingerprint"] is None:
        raise ValueError("Missing ablation runner fingerprint")
    prior = {row["video_id"]: row for row in ablation["videos"]}
    final = {row["video_id"]: row for row in full["videos"]}
    ids = release["included_video_ids"]
    if (
        len(prior) != 76
        or set(prior) != set(ids)
        or len(final) != 123
        or not set(ids) <= set(final)
    ):
        raise ValueError("Missing or duplicate video IDs")
    rows = []
    for vid in ids:
        before = prior[vid]
        after = final[vid]
        if before["status"] != "passed" or after["status"] != "passed":
            raise ValueError(f"Technical failure cannot be counted as negative: {vid}")
        if before["frames"] != after["frames"]:
            raise ValueError(f"Frame count differs between runs: {vid}")
        decisions = {group: bool(before["decisions"][group]) for group in GROUPS[:-1]}
        decisions["full"] = any(alert["should_alert"] for alert in after["alerts"])
        rows.append(
            {
                "video_id": vid,
                "truth_fall": truth[vid],
                "decisions": decisions,
                "fallen_detection_count": before["fallen_detection_count"],
                "fallen_tracked_count": before["fallen_tracked_count"],
                "temporal_event_count": before["temporal_event_count"],
                "full_alert_count": sum(alert["should_alert"] for alert in after["alerts"]),
                "first_three_shared_pass_wall_seconds": before["wall_seconds"],
                "full_pass_wall_seconds": after["wall_seconds"],
            }
        )
    result = {
        "status": "passed",
        "kind": "signed S1-S3 76-video development comparison",
        "formal_independent_test": False,
        "scope": {"videos": 76, "positive": 15, "negative": 61, "excluded": 47},
        "input_sha256": {
            **lock["sha256"],
            "ablation_report": sha256(args.ablation_report),
        },
        "groups": {group: metrics(rows, group) for group in GROUPS},
        "paired_changes_vs_full": {group: paired_changes(rows, group) for group in GROUPS[:-1]},
        "timing": {
            "first_three_shared_pass_total_wall_seconds": ablation["wall_seconds"],
            "full_scoped_sum_video_wall_seconds": sum(
                row["full_pass_wall_seconds"] for row in rows
            ),
            "full_original_123_pass_wall_seconds": full["wall_seconds"],
            "timing_comparability": (
                "Different runs; first three groups share one GPU pass and have no "
                "separate group latency."
            ),
        },
        "gpu": {
            "first_three_shared_pass_device_sampled_peak_used_mib": ablation[
                "device_sampled_peak_used_mib"
            ],
            "full_original_pass_device_sampled_peak_used_mib": full["device_sampled_peak_used_mib"],
        },
        "interpretation_limit": (
            "Temporal-to-full changes motion recheck, five-view Qwen, and alert policy "
            "together; this is not an isolated Qwen effect."
        ),
        "per_video": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": result["status"], "groups": result["groups"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
