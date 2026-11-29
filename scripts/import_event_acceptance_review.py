#!/usr/bin/env python3
"""Validate exported human event-review notes and build a conservative prediction bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument(
        "--proposal",
        type=Path,
        default=ROOT / "artifacts/event-review-20261119/评分规则建议.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    output_dir.mkdir(parents=True, exist_ok=True)

    review_dir = args.review_dir.resolve()
    manifest_path = review_dir / "review-manifest.json"
    data_path = review_dir / "review-data.json"
    manifest, data, notes, proposal = [
        load(path) for path in (manifest_path, data_path, args.notes, args.proposal)
    ]
    if (
        manifest.get("kind") != "HASH_BOUND_EVENT_ACCEPTANCE_REVIEW"
        or manifest.get("review_data_sha256") != sha256(data_path)
        or notes.get("kind") != "HASH_BOUND_EVENT_ACCEPTANCE_REVIEW_NOTES"
        or notes.get("source_online_sha256") != data.get("online_sha256")
        or notes.get("source_proposal_sha256") != data.get("proposal_sha256")
        or notes.get("source_review_data_sha256") != sha256(data_path)
        or notes.get("source_review_manifest_sha256") != sha256(manifest_path)
        or data.get("proposal_sha256") != sha256(args.proposal)
    ):
        raise ValueError("Review export is not bound to this run and review package")

    rows = {row["episode_id"]: row for row in data["rows"]}
    records = notes.get("records")
    if not isinstance(records, list):
        raise ValueError("Review export must contain a records list")
    reviewed = {row.get("episode_id"): row for row in records}
    if len(reviewed) != len(records) or None in reviewed:
        raise ValueError("Review records contain missing or duplicate episode IDs")
    required = set(manifest["required_official_episode_ids"])
    missing = sorted(required - set(reviewed))
    unknown = sorted(set(reviewed) - set(rows))
    blockers: list[dict[str, str]] = []
    quality_flags: list[dict[str, str]] = []
    if missing:
        blockers.append({"code": "missing_official_reviews", "detail": ",".join(missing)})
    if unknown:
        blockers.append({"code": "unknown_episode_ids", "detail": ",".join(unknown)})

    predictions: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    accepted_reviews = []
    allowed_person = {"target", "other", "switched", "uncertain"}
    allowed_episode = {"one", "multiple", "not_fall", "uncertain"}
    allowed_endpoint = {"reasonable", "early", "late", "unavailable", "uncertain"}
    for episode_id in sorted(required & set(reviewed)):
        source = rows[episode_id]
        note = reviewed[episode_id]
        if (
            note.get("video_id") != source["video_id"]
            or note.get("track_id") != source["track_id"]
            or not str(note.get("reviewer", "")).strip()
            or note.get("person") not in allowed_person
            or note.get("episode") not in allowed_episode
            or note.get("endpoint") not in allowed_endpoint
            or not str(note.get("physical_event_label", "")).strip()
        ):
            blockers.append({"code": "invalid_review_record", "detail": episode_id})
            continue
        if note["person"] in {"switched", "uncertain"}:
            blockers.append({"code": "person_mapping_unresolved", "detail": episode_id})
        if note["episode"] in {"multiple", "uncertain"}:
            blockers.append({"code": "physical_event_split_unresolved", "detail": episode_id})
        endpoint = source["endpoint_frame_exclusive"]
        if endpoint is None and note["endpoint"] != "unavailable":
            quality_flags.append(
                {"code": "human_endpoint_choice_with_no_system_estimate", "detail": episode_id}
            )
        if endpoint is not None and note["endpoint"] == "unavailable":
            quality_flags.append(
                {"code": "human_endpoint_choice_disagrees_with_system", "detail": episode_id}
            )
        if note["endpoint"] == "uncertain":
            quality_flags.append({"code": "endpoint_quality_not_judged", "detail": episode_id})
        if source["retained_positive_count"] != 1:
            blockers.append({"code": "multiple_retained_alerts_need_split", "detail": episode_id})
        person_id = "person-1" if note["person"] == "target" else "person-other"
        prediction = {
            "event_id": episode_id,
            "video_id": source["video_id"],
            "person_local_id": person_id,
            "start_frame": source["first_positive_frame"],
            "end_frame_exclusive": endpoint,
            "endpoint_status": source["endpoint_status"],
            "physical_event_label": note["physical_event_label"],
            "human_event_relation": note["episode"],
            "human_endpoint_quality_note": note["endpoint"],
        }
        (predictions if endpoint is not None else incomplete).append(prediction)
        accepted_reviews.append(note)

    by_video: dict[str, list[dict[str, Any]]] = {}
    for note in accepted_reviews:
        if note["episode"] == "one":
            by_video.setdefault(note["video_id"], []).append(note)
    for video_id, group in by_video.items():
        if len(group) > 1 and len({note["physical_event_label"] for note in group}) > 1:
            quality_flags.append({"code": "same_video_one_event_labels_differ", "detail": video_id})

    prediction_bundle = {
        "kind": "HASH_BOUND_REVIEWED_EVENT_PREDICTIONS",
        "formal_ground_truth": False,
        "source_online_sha256": data["online_sha256"],
        "source_review_data_sha256": sha256(data_path),
        "source_review_manifest_sha256": sha256(manifest_path),
        "source_notes_sha256": sha256(args.notes),
        "processed_video_ids": proposal["included_videos"],
        "predictions": predictions,
        "incomplete_predictions": incomplete,
    }
    bundle_path = output_dir / "prediction-bundle.json"
    bundle_path.write_text(
        json.dumps(prediction_bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result = {
        "status": "ready_for_label_release_and_event_scoring" if not blockers else "blocked",
        "required_official_reviews": len(required),
        "accepted_official_reviews": len(accepted_reviews),
        "complete_interval_predictions": len(predictions),
        "incomplete_interval_predictions": len(incomplete),
        "blockers": blockers,
        "quality_flags": quality_flags,
        "prediction_bundle_sha256": sha256(bundle_path),
    }
    summary_path = output_dir / "review-import-summary.json"
    summary_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))
    return 0 if not blockers else 2


if __name__ == "__main__":
    raise SystemExit(main())
