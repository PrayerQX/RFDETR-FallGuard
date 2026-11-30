#!/usr/bin/env python3
"""Validate a partial, hash-bound review export without changing labels or scores."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--review-dir", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)

    data_path = args.review_dir / "review-data.json"
    manifest_path = args.review_dir / "review-manifest.json"
    notes, data, manifest = map(read_json, (args.notes, data_path, manifest_path))
    expected = {
        "source_online_sha256": sha256(args.online),
        "source_review_data_sha256": sha256(data_path),
        "source_review_manifest_sha256": sha256(manifest_path),
        "source_proposal_sha256": data["proposal_sha256"],
    }
    if notes.get("kind") != "HASH_BOUND_EVENT_ACCEPTANCE_REVIEW_NOTES":
        raise ValueError("Unexpected review export kind")
    if any(notes.get(key) != value for key, value in expected.items()):
        raise ValueError("Review export is not bound to the current run")
    if data.get("online_sha256") != expected["source_online_sha256"]:
        raise ValueError("Review data is not bound to the current run")
    if manifest["review_data_sha256"] != expected["source_review_data_sha256"]:
        raise ValueError("Review manifest does not bind review data")
    rows = {row["episode_id"]: row for row in data["rows"]}
    records = notes.get("records")
    if not isinstance(records, list) or not records:
        raise ValueError("Review export has no records")
    seen = set()
    validated = []
    flags = []
    for note in records:
        episode_id = note.get("episode_id")
        if episode_id in seen or episode_id not in rows:
            raise ValueError(f"Unknown or duplicate episode: {episode_id}")
        seen.add(episode_id)
        row = rows[episode_id]
        if any(note.get(key) != row.get(key) for key in ("video_id", "video_number", "track_id")):
            raise ValueError(f"Review record does not match run: {episode_id}")
        if (
            not note.get("reviewer")
            or note.get("person") not in {"target", "other", "switched", "uncertain"}
            or note.get("episode") not in {"one", "multiple", "not_fall", "uncertain"}
            or note.get("endpoint")
            not in {"reasonable", "early", "late", "unavailable", "uncertain"}
            or not note.get("physical_event_label")
        ):
            raise ValueError(f"Incomplete review record: {episode_id}")
        if row["endpoint_frame_exclusive"] is not None and note["endpoint"] == "unavailable":
            flags.append(
                {
                    "code": "endpoint_choice_disagrees_with_system",
                    "video_number": row["video_number"],
                    "episode_id": episode_id,
                    "system_endpoint_frame_exclusive": row["endpoint_frame_exclusive"],
                }
            )
        if row["endpoint_frame_exclusive"] is None and note["endpoint"] != "unavailable":
            flags.append(
                {
                    "code": "endpoint_choice_with_no_system_estimate",
                    "video_number": row["video_number"],
                    "episode_id": episode_id,
                }
            )
        validated.append(
            {
                "video_number": row["video_number"],
                "video_id": row["video_id"],
                "episode_id": episode_id,
                "track_id": row["track_id"],
                "scoring_scope": row["scoring_scope"],
                "system_endpoint_frame_exclusive": row["endpoint_frame_exclusive"],
                "reviewer": note["reviewer"],
                "person": note["person"],
                "episode": note["episode"],
                "physical_event_label": note["physical_event_label"],
                "endpoint": note["endpoint"],
                "recorded_at": note["recorded_at"],
            }
        )
    video56 = [record for record in validated if record["video_number"] == 56]
    same_fall_video56 = (
        len(video56) == 2
        and len({record["track_id"] for record in video56}) == 2
        and all(record["person"] == "target" and record["episode"] == "one" for record in video56)
        and len({record["physical_event_label"] for record in video56}) == 1
    )
    result = {
        "kind": "PRIORITY_EVENT_REVIEW_VALIDATION",
        "status": "validated_with_quality_flags" if flags else "validated",
        "source_sha256": {
            "notes": sha256(args.notes),
            "online": expected["source_online_sha256"],
            "review_data": expected["source_review_data_sha256"],
            "review_manifest": expected["source_review_manifest_sha256"],
        },
        "record_count": len(validated),
        "video_numbers": sorted({record["video_number"] for record in validated}),
        "official_scope_record_count": sum(record["scoring_scope"] for record in validated),
        "records": validated,
        "video_56_same_person_same_fall_confirmed": same_fall_video56,
        "quality_flags": flags,
        "labels_changed": False,
        "score_changed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary_keys = (
        "status",
        "record_count",
        "video_numbers",
        "video_56_same_person_same_fall_confirmed",
        "quality_flags",
    )
    print(json.dumps({key: result[key] for key in summary_keys}, ensure_ascii=False))


if __name__ == "__main__":
    main()
