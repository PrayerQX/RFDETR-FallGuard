#!/usr/bin/env python3
"""Evaluate S1-S3 events only after a hash-bound human label release is approved."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fallguard.evaluation.annotations import require_reviewed_release, sha256, valid_frame_interval
from fallguard.evaluation.event import EventEvaluator, EventMatchProtocol
from fallguard.schemas import GroundTruthEvent, PredictedEvent


def evaluate(
    videos: list[dict[str, Any]],
    events: list[dict[str, Any]],
    prediction_bundle: dict[str, Any],
    *,
    temporal_iou_min: float,
) -> dict[str, Any]:
    by_video = {r["video_id"]: r for r in videos}
    processed = prediction_bundle.get("processed_video_ids", [])
    if len(processed) != len(set(processed)) or not set(by_video).issubset(processed):
        raise ValueError("Prediction coverage must include every scored video, including negatives")
    all_predictions = prediction_bundle.get("predictions")
    if not isinstance(all_predictions, list):
        raise ValueError("Prediction bundle must declare a predictions list (possibly empty)")
    all_incomplete = prediction_bundle.get("incomplete_predictions", [])
    if not isinstance(all_incomplete, list):
        raise ValueError("incomplete_predictions must be a list (possibly empty)")
    if any(p.get("video_id") not in processed for p in [*all_predictions, *all_incomplete]):
        raise ValueError("Prediction refers to a video not declared processed")
    predictions = [r for r in all_predictions if r["video_id"] in by_video]
    incomplete = [r for r in all_incomplete if r["video_id"] in by_video]
    ids = [r.get("event_id") for r in [*predictions, *incomplete]]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Prediction event IDs must be nonempty and globally unique")
    people = sorted(
        {
            (r["video_id"], r.get("person_local_id", ""))
            for r in [*events, *predictions, *incomplete]
        }
    )
    if any(not person for _, person in people):
        raise ValueError(
            "Human person_local_id mapping is required; raw tracker IDs are insufficient"
        )
    person_ids = {person: index + 1 for index, person in enumerate(people)}
    truth_objects = []
    prediction_objects = []
    for row in events:
        truth_objects.append(
            GroundTruthEvent(
                event_id=row["ground_truth_event_id"],
                source_id=row["video_id"],
                session_id="reviewed-label-release",
                start_time=row["start_frame"],
                end_time=row["end_frame_exclusive"],
                track_id=person_ids[(row["video_id"], row["person_local_id"])],
            )
        )
    for row in predictions:
        if not valid_frame_interval(
            row.get("start_frame"),
            row.get("end_frame_exclusive"),
            by_video[row["video_id"]]["total_frames"],
        ):
            raise ValueError(f"Invalid predicted interval: {row['event_id']}")
        prediction_objects.append(
            PredictedEvent(
                event_id=row["event_id"],
                source_id=row["video_id"],
                session_id="reviewed-label-release",
                start_time=row["start_frame"],
                end_time=row["end_frame_exclusive"],
                track_id=person_ids[(row["video_id"], row["person_local_id"])],
            )
        )
    for row in incomplete:
        start = row.get("start_frame")
        if (
            type(start) is not int
            or not 0 <= start < by_video[row["video_id"]]["total_frames"]
            or row.get("end_frame_exclusive") is not None
        ):
            raise ValueError(f"Invalid incomplete prediction: {row['event_id']}")
    # Matching in frame coordinates avoids treating average FPS as precise VFR timestamps.
    evaluator = EventEvaluator(EventMatchProtocol(temporal_iou_min, None, "and", "same_track"))
    matches = evaluator.match(truth_objects, prediction_objects)
    tp = len(matches)
    fp = len(predictions) - tp + len(incomplete)
    fn = len(events) - tp
    duration = sum(float(v["duration_seconds"]) for v in videos)
    if duration <= 0:
        raise ValueError("Scored duration must be positive")
    event_by_id = {r["ground_truth_event_id"]: r for r in events}
    truth_videos = {r["video_id"] for r in events}
    predicted_videos = {r["video_id"] for r in [*predictions, *incomplete]}
    negative_videos = set(by_video) - truth_videos
    video_fp = len(negative_videos & predicted_videos)
    return {
        "evaluation_kind": "HUMAN_RELEASED_DEVELOPMENT_EVENTS",
        "scope": "S1-S3 development; not an independent locked test",
        "matching": {
            "temporal_iou_min": temporal_iou_min,
            "unit": "original_frame",
            "same_person_required": True,
            "one_to_one": True,
        },
        "true_positive_events": tp,
        "false_positive_events": fp,
        "false_negative_events": fn,
        "incomplete_prediction_count": len(incomplete),
        "incomplete_prediction_handling": (
            "Retained in the fixed video scope and counted as an unmatched prediction; "
            "ground truth remains eligible for another complete prediction match."
        ),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "false_alarms_per_test_video_hour": fp * 3600 / duration,
        "scored_video_count": len(videos),
        "scored_duration_seconds": duration,
        "video_specificity": (len(negative_videos) - video_fp) / len(negative_videos)
        if negative_videos
        else None,
        "event_specificity": None,
        "event_specificity_unavailable_reason": "No independently defined negative event windows",
        "alert_delay_seconds": None,
        "alert_delay_unavailable_reason": (
            "Requires actual alert trigger timestamps and checked video PTS"
        ),
        "matches": [
            {
                "ground_truth_id": m.ground_truth_id,
                "prediction_id": m.predicted_id,
                "temporal_iou": m.temporal_iou,
                "onset_error_frames": m.start_delay_seconds,
                "video_id": event_by_id[m.ground_truth_id]["video_id"],
            }
            for m in matches
        ],
        "ignored_prediction_count_outside_scored_videos": (
            len(all_predictions) + len(all_incomplete) - len(predictions) - len(incomplete)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotation-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))["records"]
    release = json.loads(args.release.read_text(encoding="utf-8"))
    try:
        videos, events, excluded = require_reviewed_release(args.annotation_dir, manifest, release)
        if args.check_only:
            result = {"status": "READY", "videos": len(videos), "events": len(events)}
        else:
            if args.predictions is None:
                raise ValueError("--predictions is required unless --check-only is used")
            threshold = release.get("temporal_iou_min")
            if not isinstance(threshold, (int, float)) or not 0 < threshold <= 1:
                raise ValueError("Release must freeze temporal_iou_min in (0, 1]")
            bundle = json.loads(args.predictions.read_text(encoding="utf-8"))
            result = evaluate(videos, events, bundle, temporal_iou_min=threshold)
            result["predictions_sha256"] = sha256(args.predictions)
        result.update(
            {
                "release_sha256": sha256(args.release),
                "manifest_sha256": sha256(args.manifest),
                "excluded_video_ids": excluded,
                "label_version": release["label_version"],
            }
        )
    except (ValueError, KeyError) as error:
        result = {
            "status": "BLOCKED_LABEL_REVIEW",
            "reason": str(error),
            "formal_ground_truth": False,
        }
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(result, ensure_ascii=True))
        raise SystemExit(2) from error
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
