#!/usr/bin/env python3
"""Replay a Qwen semantic gate on the same signed development candidates."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/qwen-gate-ablation-20261130"
LABELS = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
FULL = ROOT / "artifacts/s4-readiness-20261129/current-code-online-all/online-report.json"
FREEZE = ROOT / "artifacts/s4-readiness-20261129/freeze-current-development-pipeline.json"
INPUTS = {
    "protocol": ROOT / "docs/qwen_gate_ablation_protocol_20261130.md",
    "full_report": FULL,
    "release": LABELS / "release-approved.json",
    "video_reviews": LABELS / "video_reviews.jsonl",
    "freeze": FREEZE,
    "four_group_score": ROOT / "artifacts/development-ablation-20261130/video-score.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def ratio(n: int, d: int) -> float | None:
    return n / d if d else None


def metric(rows: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    tp = sum(row["truth_fall"] and row["decisions"][arm] for row in rows)
    fp = sum(not row["truth_fall"] and row["decisions"][arm] for row in rows)
    fn = sum(row["truth_fall"] and not row["decisions"][arm] for row in rows)
    tn = sum(not row["truth_fall"] and not row["decisions"][arm] for row in rows)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity": ratio(tn, tn + fp),
        "coverage": ratio(len(rows), 76),
    }


def complete_views(event: dict[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    views = {
        frame["role"]: frame
        for frame in event["keyframes"]
        if frame.get("person_crop") or frame.get("full_frame")
    }
    if not all(role in views for role in ("before", "during", "after")):
        return False, []
    chosen = [views[role] for role in ("before", "during", "after")]
    return (
        chosen[0]["frame_id"] < chosen[1]["frame_id"] < chosen[2]["frame_id"]
        and chosen[0]["timestamp_seconds"]
        < chosen[1]["timestamp_seconds"]
        < chosen[2]["timestamp_seconds"],
        chosen,
    )


def verify_image(frame: dict[str, Any]) -> None:
    for key in ("person_crop", "full_frame"):
        ref = frame.get(key)
        if ref is None:
            continue
        path = Path(ref["path"])
        if not path.is_file() or sha256(path) != ref["sha256"]:
            raise ValueError(f"Missing or modified candidate image: {path}")


def verify_context_images(event: dict[str, Any]) -> None:
    metadata = event["metadata"]
    if metadata.get("five_view_status") != "verified":
        return
    for role in ("before", "after"):
        path = Path(metadata[f"five_view_{role}_path"])
        if not path.is_file() or sha256(path) != metadata[f"five_view_{role}_sha256"]:
            raise ValueError(f"Missing or modified context image: {path}")


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "score.json")
    args = parser.parse_args()
    lock = read(OUT / "preregistered-inputs.json")
    if sha256(Path(__file__)) != lock["sha256"]["scorer"]:
        raise ValueError("Preregistered scoring code changed")
    for key, path in INPUTS.items():
        if sha256(path) != lock["sha256"][key]:
            raise ValueError(f"Preregistered input changed: {key}")
    release = read(INPUTS["release"])
    full = read(FULL)
    freeze = read(FREEZE)
    if release["status"] != "approved" or len(release["included_video_ids"]) != 76:
        raise ValueError("Expected the approved 76-video release")
    if (
        full["status"] != "passed"
        or full["expected_videos"] != 123
        or full["execution_fingerprint"] != freeze["execution_fingerprint"]
    ):
        raise ValueError("Frozen full run verification failed")
    reviews = {
        review["video_id"]: review
        for line in INPUTS["video_reviews"].read_text(encoding="utf-8").splitlines()
        if (review := json.loads(line))
    }
    videos = {video["video_id"]: video for video in full["videos"]}
    ids = release["included_video_ids"]
    if len(videos) != 123 or not set(ids) <= set(videos):
        raise ValueError("Full run is missing or duplicating video IDs")
    rows = []
    totals: Counter[str] = Counter()
    for vid in ids:
        review = reviews[vid]
        video = videos[vid]
        if (
            review["review_status"] != "reviewed"
            or review["video_decision"] not in {"fall", "not_fall"}
            or video["status"] != "passed"
            or video["semantic_unavailable_alerts"]
            or video["five_view_provider_errors"]
        ):
            raise ValueError(f"Invalid signed or technical status: {vid}")
        alerts = {alert["event_id"]: alert for alert in video["alerts"]}
        events = {event["event_id"]: event for event in video["events"]}
        if (
            len(alerts) != len(video["alerts"])
            or len(events) != len(video["events"])
            or set(alerts) != set(events)
        ):
            raise ValueError(f"Candidate and final alert IDs differ: {vid}")
        candidates = []
        for event in video["events"]:
            eligible, frames = complete_views(event)
            alert = alerts[event["event_id"]]
            assessment = alert["semantic_assessment"]
            if assessment is None or assessment["provider"] != "local_qwen":
                raise ValueError(f"Missing matched Qwen assessment: {vid}/{event['event_id']}")
            if eligible:
                if not assessment["provider_success"] or not assessment["schema_valid"]:
                    raise ValueError(f"Invalid matched Qwen assessment: {vid}/{event['event_id']}")
                for frame in frames:
                    verify_image(frame)
                verify_context_images(event)
            totals["all_candidates"] += 1
            totals["eligible_candidates" if eligible else "excluded_incomplete_views"] += 1
            candidates.append(
                {
                    "event_id": event["event_id"],
                    "start_frame": event["start_frame"],
                    "eligible": eligible,
                    "view_frames": {frame["role"]: frame["frame_id"] for frame in frames},
                    "qwen_decision": assessment["decision"],
                    "qwen_provider_success": assessment["provider_success"],
                    "qwen_schema_valid": assessment["schema_valid"],
                    "qwen_on_pass": bool(
                        eligible
                        and assessment["provider_success"]
                        and assessment["schema_valid"]
                        and assessment["decision"] == "fall"
                    ),
                    "full_actual_alert": alert["should_alert"],
                }
            )
        decisions = {
            "qwen_off": any(item["eligible"] for item in candidates),
            "qwen_on": any(item["qwen_on_pass"] for item in candidates),
            "full_actual_reference": any(alert["should_alert"] for alert in video["alerts"]),
        }
        totals["semantic_assessments"] += len(video["semantic_assessments"])
        rows.append(
            {
                "video_id": vid,
                "truth_fall": review["video_decision"] == "fall",
                "decisions": decisions,
                "candidates": candidates,
                "recorded_qwen_latency_ms": sum(
                    assessment["latency_ms"] or 0 for assessment in video["semantic_assessments"]
                ),
            }
        )
    if len(rows) != 76 or sum(row["truth_fall"] for row in rows) != 15:
        raise ValueError("Expected 76 videos and 15 positive labels")
    groups = {arm: metric(rows, arm) for arm in ("qwen_off", "qwen_on", "full_actual_reference")}
    prior = read(INPUTS["four_group_score"])
    if groups["full_actual_reference"] != prior["groups"]["full"]:
        raise ValueError("Full reference differs from completed four-group comparison")
    changed = [
        {
            "video_id": row["video_id"],
            "truth_fall": row["truth_fall"],
            "qwen_off": row["decisions"]["qwen_off"],
            "qwen_on": row["decisions"]["qwen_on"],
        }
        for row in rows
        if row["decisions"]["qwen_off"] != row["decisions"]["qwen_on"]
    ]
    result = {
        "status": "passed",
        "kind": "fixed-candidate Qwen semantic-gate development ablation",
        "formal_independent_test": False,
        "scope": {"videos": 76, "positive": 15, "negative": 61, **dict(totals)},
        "input_sha256": lock["sha256"],
        "groups": groups,
        "changed_video_decisions": changed,
        "recorded_qwen_inference_seconds": sum(row["recorded_qwen_latency_ms"] for row in rows)
        / 1000,
        "latency_limit": (
            "Recorded model inference only; this offline replay does not measure "
            "no-Qwen end-to-end runtime."
        ),
        "per_video": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"scope": result["scope"], "groups": groups}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
