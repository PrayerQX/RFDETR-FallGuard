#!/usr/bin/env python3
"""Prepare, but do not sign, the approved 76/47 development scoring label release."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from fallguard.evaluation.annotations import require_reviewed_release

ROOT = Path(__file__).resolve().parents[1]
RULE_VERSION = "event-score-v1.0-20261119"
LABEL_VERSION = "gmdcsa24-s1-s3-reviewed-20261119"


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


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=ROOT / "artifacts/ai-assistance/20261017/development-snapshot",
    )
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/processed/gmdcsa24/manifest.json"
    )
    parser.add_argument(
        "--proposal",
        type=Path,
        default=ROOT / "artifacts/event-review-20261119/评分规则建议.json",
    )
    parser.add_argument(
        "--confirmation",
        type=Path,
        default=ROOT / "artifacts/event-review-20261119/评分规则确认记录.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    output.mkdir(parents=True, exist_ok=True)

    proposal = load_json(args.proposal)
    confirmation = load_json(args.confirmation)
    manifest = load_json(args.manifest)["records"]
    video_path = args.source_dir / "video_reviews.jsonl"
    event_path = args.source_dir / "ground_truth_events.jsonl"
    uncertain_path = args.source_dir / "uncertain_segments.jsonl"
    for path in (video_path, event_path, uncertain_path):
        relative = str(path.resolve().relative_to(ROOT))
        expected = confirmation["input_sha256"].get(relative)
        if expected != sha256(path):
            raise ValueError(f"Confirmed label input changed: {relative}")
    if confirmation.get("approved_proposal_sha256") != sha256(args.proposal) or proposal.get(
        "counts"
    ) != {"included": 76, "fall": 15, "not_fall": 61, "excluded": 47}:
        raise ValueError("Approved proposal mismatch")

    included = set(proposal["included_videos"])
    excluded = {row["video_id"]: ", ".join(row["reasons"]) for row in proposal["excluded_videos"]}
    videos = load_jsonl(video_path)
    events = load_jsonl(event_path)
    uncertain = load_jsonl(uncertain_path)
    derived_videos = []
    for source in videos:
        row = copy.deepcopy(source)
        if row["video_id"] in included:
            row["rule_version"] = RULE_VERSION
            row["scoreable_event_main"] = True
        else:
            row["scoreable_event_main"] = False
        derived_videos.append(row)
    derived_events = []
    for source in events:
        row = copy.deepcopy(source)
        if row["video_id"] in included:
            row["rule_version"] = RULE_VERSION
        derived_events.append(row)

    write_jsonl(output / "video_reviews.jsonl", derived_videos)
    write_jsonl(output / "ground_truth_events.jsonl", derived_events)
    write_jsonl(output / "uncertain_segments.jsonl", uncertain)
    rules = """# Frozen development event-scoring protocol

Status: candidate prepared from the user's approved 2026-11-19 scope and matching rule.

- Scope: GMDCSA-24 S1-S3 development only; 76 included videos and 47 whole-video exclusions.
- Coordinates: zero-based, half-open original-frame intervals `[start, end)`.
- Matching: same human person, greedy one-to-one, temporal IoU at least 0.30.
- A missing predicted endpoint never removes a video from the fixed scope. It is reported and
  counted as an unmatched prediction in the conservative sensitivity result.
- This release is development evidence, not an independent locked-test result.
"""
    (output / "annotation_rules.md").write_text(rules, encoding="utf-8")
    hashed_names = (
        "video_reviews.jsonl",
        "ground_truth_events.jsonl",
        "uncertain_segments.jsonl",
        "annotation_rules.md",
    )
    candidate = {
        "status": "awaiting_human_release_approval",
        "signed_by": None,
        "signed_at": None,
        "label_version": LABEL_VERSION,
        "rule_version": RULE_VERSION,
        "included_video_ids": proposal["included_videos"],
        "excluded_videos": excluded,
        "temporal_iou_min": 0.3,
        "source_proposal_sha256": sha256(args.proposal),
        "source_confirmation_sha256": sha256(args.confirmation),
        "source_label_sha256": {
            str(path.resolve().relative_to(ROOT)): sha256(path)
            for path in (video_path, event_path, uncertain_path)
        },
        "sha256": {name: sha256(output / name) for name in hashed_names},
    }
    candidate_path = output / "release-candidate.json"
    candidate_path.write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    preflight_release = {
        **candidate,
        "status": "approved",
        "signed_by": "PRECHECK_ONLY_NOT_A_SIGNATURE",
        "signed_at": "2026-11-26T00:00:00+08:00",
    }
    selected_videos, selected_events, excluded_ids = require_reviewed_release(
        output, manifest, preflight_release
    )
    if len(selected_videos) != 76 or len(selected_events) != 15 or len(excluded_ids) != 47:
        raise ValueError("Derived release does not match approved 76/15/47 counts")
    result = {
        "status": "ready_for_human_release_approval",
        "candidate_sha256": sha256(candidate_path),
        "included_videos": len(selected_videos),
        "included_events": len(selected_events),
        "excluded_videos": len(excluded_ids),
        "content_changes": (
            "Administrative derived copy only: froze rule_version and scoreable flags for the "
            "approved 76-video partition; source labels and event boundaries were not modified."
        ),
    }
    (output / "preflight-summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
