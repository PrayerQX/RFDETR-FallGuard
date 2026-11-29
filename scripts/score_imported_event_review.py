#!/usr/bin/env python3
"""Score the 76-video reviewed development partition without claiming a signed release."""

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


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-dir", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--review-data", type=Path, required=True)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--cross-track-adjudication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    import_summary = read_json(args.import_dir / "review-import-summary.json")
    bundle = read_json(args.import_dir / "prediction-bundle.json")
    candidate = read_json(args.label_dir / "release-candidate.json")
    data = read_json(args.review_data)
    notes = read_json(args.notes)
    adjudication = read_json(args.cross_track_adjudication)
    if (
        import_summary["status"] != "ready_for_label_release_and_event_scoring"
        or import_summary["blockers"]
        or import_summary["accepted_official_reviews"] != 21
        or import_summary["prediction_bundle_sha256"]
        != sha256(args.import_dir / "prediction-bundle.json")
        or bundle["source_notes_sha256"] != sha256(args.notes)
        or bundle["source_review_data_sha256"] != sha256(args.review_data)
        or bundle["source_online_sha256"] != data["online_sha256"]
        or notes["source_online_sha256"] != data["online_sha256"]
        or candidate["status"] != "awaiting_human_release_approval"
        or candidate["temporal_iou_min"] != 0.3
    ):
        raise ValueError("Review, scoring scope, or provenance mismatch")
    for name, expected in candidate["sha256"].items():
        if sha256(args.label_dir / name) != expected:
            raise ValueError(f"Derived label copy changed: {name}")
    videos = [
        row
        for row in read_jsonl(args.label_dir / "video_reviews.jsonl")
        if row["video_id"] in set(candidate["included_video_ids"])
    ]
    selected = {video["video_id"] for video in videos}
    events = [
        event
        for event in read_jsonl(args.label_dir / "ground_truth_events.jsonl")
        if event["video_id"] in selected
    ]
    if len(videos) != 76 or len(events) != 15 or set(bundle["processed_video_ids"]) != selected:
        raise ValueError("Approved 76-video/15-event scoring scope changed")
    positive_by_video: dict[str, list[dict[str, Any]]] = {}
    for record in notes["records"]:
        if record["person"] == "target" and record["episode"] == "one":
            positive_by_video.setdefault(record["video_id"], []).append(record)
    cross_track_videos = {
        video_id: records for video_id, records in positive_by_video.items() if len(records) > 1
    }
    if (
        adjudication.get("status") != "human_confirmed"
        or adjudication.get("physical_event_relation") != "same_human_same_fall"
        or adjudication.get("source_human_review_sha256") != sha256(args.notes)
        or adjudication.get("video_id") != "subject-1/fall/03"
        or set(adjudication.get("episode_ids", []))
        != {record["episode_id"] for record in cross_track_videos["subject-1/fall/03"]}
        or set(cross_track_videos) != {"subject-1/fall/03", "subject-1/fall/04"}
        or len(
            {record["physical_event_label"] for record in cross_track_videos["subject-1/fall/04"]}
        )
        != 1
    ):
        raise ValueError("Cross-track human adjudication or duplicate-video scope changed")
    result = evaluate(videos, events, bundle, temporal_iou_min=0.3)
    result.update(
        {
            "status": "reviewed_development_result_pending_label_release",
            "evaluation_kind": "HUMAN_MAPPED_DEVELOPMENT_EVENT_DIAGNOSTIC",
            "formal_ground_truth_release_signed": False,
            "independent_test": False,
            "note": (
                "All 21 positive groups were reviewed and mapped to the human person. "
                "The label release candidate remains unsigned; S4 was not scored. "
                "Missing predicted endpoints stayed in the fixed 76-video scope and count as "
                "unmatched predictions. Endpoint quality choices are reported separately."
            ),
            "source_sha256": {
                "review_notes": sha256(args.notes),
                "review_data": sha256(args.review_data),
                "prediction_bundle": sha256(args.import_dir / "prediction-bundle.json"),
                "label_release_candidate": sha256(args.label_dir / "release-candidate.json"),
                "cross_track_adjudication": sha256(args.cross_track_adjudication),
            },
            "cross_track_duplicate_videos": sorted(cross_track_videos),
            "cross_track_duplicate_extra_alerts": sum(
                len(records) - 1 for records in cross_track_videos.values()
            ),
            "human_review_records": len(notes["records"]),
            "endpoint_quality_selection": {
                choice: sum(record["endpoint"] == choice for record in notes["records"])
                for choice in ("reasonable", "early", "late", "unavailable", "uncertain")
            },
            "review_quality_flags": import_summary["quality_flags"],
            "video_decision_confusion": {
                "fall_videos_with_alert": sum(
                    video["video_id"]
                    in {row["video_id"] for row in data["rows"] if row["scoring_scope"]}
                    and video["video_decision"] == "fall"
                    for video in videos
                ),
                "fall_videos_without_alert": sum(
                    video["video_id"]
                    not in {row["video_id"] for row in data["rows"] if row["scoring_scope"]}
                    and video["video_decision"] == "fall"
                    for video in videos
                ),
                "not_fall_videos_with_alert": sum(
                    video["video_id"]
                    in {row["video_id"] for row in data["rows"] if row["scoring_scope"]}
                    and video["video_decision"] == "not_fall"
                    for video in videos
                ),
                "not_fall_videos_without_alert": sum(
                    video["video_id"]
                    not in {row["video_id"] for row in data["rows"] if row["scoring_scope"]}
                    and video["video_decision"] == "not_fall"
                    for video in videos
                ),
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
                    "status",
                    "true_positive_events",
                    "false_positive_events",
                    "false_negative_events",
                    "precision",
                    "recall",
                    "f1",
                    "incomplete_prediction_count",
                    "video_decision_confusion",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
