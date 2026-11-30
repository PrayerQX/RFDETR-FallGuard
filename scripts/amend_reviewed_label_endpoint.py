#!/usr/bin/env python3
"""Create a new hash-bound label release for one human-confirmed endpoint correction."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from fallguard.evaluation.annotations import require_reviewed_release

TARGET_VIDEO = "subject-3/fall/13"
TARGET_EVENT = f"{TARGET_VIDEO}#gt-1"
RELEASE_FILES = (
    "video_reviews.jsonl",
    "ground_truth_events.jsonl",
    "uncertain_segments.jsonl",
    "annotation_rules.md",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-dir", type=Path, required=True)
    parser.add_argument("--parent-release", type=Path, required=True)
    parser.add_argument("--clarification", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Output directory must be new or empty")

    parent = read_json(args.parent_release)
    clarification = read_json(args.clarification)
    manifest = read_json(args.manifest)["records"]
    if clarification.get("status") != "video_115_exact_boundary_confirmed":
        raise ValueError("Human confirmation is missing")
    correction = next(
        (item for item in clarification["clarifications"] if item["video_id"] == TARGET_VIDEO),
        None,
    )
    if (
        correction is None
        or correction.get("boundary_confirmed_by") != parent.get("signed_by")
        or correction.get("existing_signed_gt_end_frame_exclusive") != 63
        or correction.get("exact_revised_gt_end_frame_exclusive") != 81
        or parent.get("status") != "approved"
        or TARGET_VIDEO not in parent.get("included_video_ids", [])
    ):
        raise ValueError("Correction, signer, or released scope mismatch")
    old_videos, old_events, old_excluded = require_reviewed_release(
        args.parent_dir, manifest, parent
    )
    if len(old_videos) != 76 or len(old_events) != 15 or len(old_excluded) != 47:
        raise ValueError("Parent release scope changed")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name in RELEASE_FILES:
        shutil.copy2(args.parent_dir / name, args.output_dir / name)
    event_path = args.output_dir / "ground_truth_events.jsonl"
    lines = event_path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
    changed = 0
    old_target = None
    new_target = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("ground_truth_event_id") != TARGET_EVENT:
            continue
        if row["end_frame_exclusive"] != 63 or row["start_frame"] != 43:
            raise ValueError("Parent event boundary changed")
        old_target = dict(row)
        row["end_frame_exclusive"] = 81
        row["end_min_frame"] = 81
        row["end_max_frame"] = 81
        row["reviewed_at"] = correction["boundary_confirmed_at"][:10]
        row["boundary_amendment"] = {
            "previous_end_frame_exclusive": 63,
            "confirmed_end_frame_exclusive": 81,
            "confirmed_by": correction["boundary_confirmed_by"],
            "confirmed_at": correction["boundary_confirmed_at"],
            "source_clarification_sha256": sha256(args.clarification),
        }
        ending = "\r\n" if line.endswith("\r\n") else "\n" if line.endswith("\n") else ""
        lines[index] = json.dumps(row, ensure_ascii=False) + ending
        new_target = row
        changed += 1
    if changed != 1:
        raise ValueError(f"Expected one target event, found {changed}")
    event_path.write_text("".join(lines), encoding="utf-8")

    release = {
        "status": "approved",
        "signed_by": correction["boundary_confirmed_by"],
        "signed_at": correction["boundary_confirmed_at"],
        "label_version": "gmdcsa24-s1-s3-reviewed-20261129-end81",
        "rule_version": parent["rule_version"],
        "included_video_ids": parent["included_video_ids"],
        "excluded_videos": parent["excluded_videos"],
        "temporal_iou_min": parent["temporal_iou_min"],
        "parent_release_sha256": sha256(args.parent_release),
        "source_clarification_sha256": sha256(args.clarification),
        "amended_event_id": TARGET_EVENT,
        "sha256": {name: sha256(args.output_dir / name) for name in RELEASE_FILES},
    }
    new_videos, new_events, new_excluded = require_reviewed_release(
        args.output_dir, manifest, release
    )
    if (
        len(new_videos) != 76
        or len(new_events) != 15
        or len(new_excluded) != 47
        or {row["ground_truth_event_id"] for row in new_events}
        != {row["ground_truth_event_id"] for row in old_events}
    ):
        raise ValueError("Amended release scope changed")
    (args.output_dir / "release-approved.json").write_text(
        json.dumps(release, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    audit = {
        "status": "approved_single_boundary_amendment",
        "event_id": TARGET_EVENT,
        "old_event": old_target,
        "new_event": new_target,
        "changed_event_count": changed,
        "videos": len(new_videos),
        "events": len(new_events),
        "excluded_videos": len(new_excluded),
        "parent_release_sha256": release["parent_release_sha256"],
        "amended_release_sha256": sha256(args.output_dir / "release-approved.json"),
    }
    (args.output_dir / "amendment-audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: audit[key]
                for key in ("status", "changed_event_count", "videos", "events", "excluded_videos")
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
