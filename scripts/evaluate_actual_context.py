#!/usr/bin/env python3
"""Evaluate one complete actual S1-S3 run against the reviewed development snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from evaluate_motion_rechecks import metrics

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online-report", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.online_report.read_text(encoding="utf8"))
    baseline = json.loads(args.baseline.read_text(encoding="utf8"))
    label_path = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    labels = {
        r["video_id"]: r
        for r in (json.loads(line) for line in label_path.read_text(encoding="utf8").splitlines())
    }
    manifest = {
        r["video_id"]: r
        for r in json.loads(manifest_path.read_text(encoding="utf8"))["records"]
        if r["subject_id"] in (1, 2, 3)
    }
    if (
        report["status"] != "passed"
        or len(report["videos"]) != 123
        or set(labels) != set(manifest)
        or set(labels) != {v["video_id"] for v in report["videos"]}
        or report["manifest_sha256"] != sha(manifest_path)
        or baseline["video_reviews_sha256"] != sha(label_path)
    ):
        raise ValueError("Scope, provenance or label snapshot changed")
    old_rows = {row["video_id"]: row for row in baseline["rows"]}
    if set(old_rows) != set(labels):
        raise ValueError("Baseline video scope differs")
    rows = []
    statuses: Counter[str] = Counter()
    verified_views: Counter[str] = Counter()
    for video in report["videos"]:
        vid = video["video_id"]
        label = labels[vid]
        if label["review_status"] != "reviewed" or label["video_decision"] not in (
            "fall",
            "not_fall",
        ):
            raise ValueError(f"Video label not reviewed: {vid}")
        expected = label["video_decision"] == "fall"
        if old_rows[vid]["expected"] != expected or video["frames"] != manifest[vid]["frames"]:
            raise ValueError(f"Video label or frame count differs: {vid}")
        events = {e["event_id"]: e for e in video["events"]}
        if any(a["event_id"] not in events for a in video["alerts"]):
            raise ValueError(f"Alert missing event: {vid}")
        for e in events.values():
            m = e["metadata"]
            if "five_view_status" in m:
                statuses[m["five_view_status"]] += 1
                if m["five_view_status"] == "verified":
                    verified_views[str(m["context_view_count"])] += 1
        rows.append(
            {
                "video_id": vid,
                "expected": expected,
                "actual": any(a["should_alert"] for a in video["alerts"]),
                "baseline_actual": old_rows[vid]["online_with_motion"],
                "wall_seconds": video["wall_seconds"],
                "frames": video["frames"],
            }
        )
    duration_seconds = sum(r["frames"] / manifest[r["video_id"]]["fps"] for r in rows)
    semantic_ms = sorted(
        s["latency_ms"]
        for v in report["videos"]
        for s in v["semantic_assessments"]
        if s.get("latency_ms") is not None
    )
    result = {
        "kind": "ACTUAL_CONTEXT_ONLINE_DEVELOPMENT_EVALUATION",
        "formal_accuracy": False,
        "note": (
            "The development set informed configuration and prompts; this is not an "
            "independent test. The baseline used a different alert policy."
        ),
        "online_sha256": sha(args.online_report),
        "baseline_sha256": sha(args.baseline),
        "labels_sha256": sha(label_path),
        "manifest_sha256": sha(manifest_path),
        "actual": metrics(rows, "actual"),
        "baseline_actual": metrics(rows, "baseline_actual"),
        "by_subject": {
            subject: metrics([r for r in rows if r["video_id"].startswith(subject + "/")], "actual")
            for subject in ("subject-1", "subject-2", "subject-3")
        },
        "false_positive_videos": [r["video_id"] for r in rows if r["actual"] and not r["expected"]],
        "false_negative_videos": [r["video_id"] for r in rows if not r["actual"] and r["expected"]],
        "context_status_counts": dict(statuses),
        "verified_context_views": dict(verified_views),
        "semantic_calls": sum(len(v["semantic_assessments"]) for v in report["videos"]),
        "semantic_latency_ms_p50": statistics.median(semantic_ms) if semantic_ms else None,
        "semantic_latency_ms_p95": (
            semantic_ms[math.ceil(0.95 * len(semantic_ms)) - 1] if semantic_ms else None
        ),
        "wall_seconds_including_model_load": report["wall_seconds"],
        "total_video_seconds": duration_seconds,
        "mean_processing_frames_per_second_including_load": sum(r["frames"] for r in rows)
        / report["wall_seconds"],
        "device_sampled_peak_used_mib": report["device_sampled_peak_used_mib"],
        "rows": rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
