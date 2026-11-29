#!/usr/bin/env python3
"""Compute a clearly non-formal diagnostic before human person/event mapping is imported."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from evaluate_reviewed_events import evaluate

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--review-data",
        type=Path,
        default=ROOT / "artifacts/event-acceptance-20261126/review-current-final/review-data.json",
    )
    parser.add_argument(
        "--label-dir",
        type=Path,
        default=ROOT / "artifacts/event-acceptance-20261126/label-release-candidate",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    data = load_json(args.review_data)
    videos = [
        row
        for row in load_jsonl(args.label_dir / "video_reviews.jsonl")
        if row.get("scoreable_event_main") is True
    ]
    events = [
        row
        for row in load_jsonl(args.label_dir / "ground_truth_events.jsonl")
        if row["video_id"] in {video["video_id"] for video in videos}
    ]
    official_rows = [row for row in data["rows"] if row["scoring_scope"]]
    complete: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    for row in official_rows:
        prediction = {
            "event_id": row["episode_id"],
            "video_id": row["video_id"],
            "person_local_id": "person-1",
            "start_frame": row["first_positive_frame"],
            "end_frame_exclusive": row["endpoint_frame_exclusive"],
            "endpoint_status": row["endpoint_status"],
        }
        (complete if row["endpoint_frame_exclusive"] is not None else incomplete).append(prediction)
    bundle = {
        "processed_video_ids": [video["video_id"] for video in videos],
        "predictions": complete,
        "incomplete_predictions": incomplete,
    }
    result = evaluate(videos, events, bundle, temporal_iou_min=0.3)
    result.update(
        {
            "evaluation_kind": "UNREVIEWED_PERSON_MAPPING_DIAGNOSTIC",
            "formal_ground_truth": False,
            "status": "diagnostic_only_awaiting_human_event_review",
            "identity_assumption": (
                "Every predicted track was temporarily mapped to person-1. This assumption is "
                "not accepted for final scoring."
            ),
            "deduplication_limit": (
                "Different tracker IDs were not merged; the final one-to-one score retains extra "
                "predictions as false positives unless runtime already suppressed them."
            ),
            "source_sha256": {
                "review-data.json": sha256(args.review_data),
                "video_reviews.jsonl": sha256(args.label_dir / "video_reviews.jsonl"),
                "ground_truth_events.jsonl": sha256(args.label_dir / "ground_truth_events.jsonl"),
            },
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "true_positive_events",
                    "false_positive_events",
                    "false_negative_events",
                    "precision",
                    "recall",
                    "f1",
                    "incomplete_prediction_count",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
