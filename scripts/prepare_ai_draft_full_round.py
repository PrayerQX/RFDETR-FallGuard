#!/usr/bin/env python3
"""Adapt the complete Small run to an isolated, unsigned AI-draft screening bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validate_1080ti import sha256, write_json

from fallguard.implementation_fingerprint import pipeline_implementation_sha256


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-manifest", type=Path, default=root / "data/processed/gmdcsa24/manifest.json"
    )
    parser.add_argument(
        "--draft",
        type=Path,
        default=root / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl",
    )
    parser.add_argument("--batch", type=Path, default=root / "artifacts/batch-1080ti-20261018")
    parser.add_argument(
        "--output", type=Path, default=root / "artifacts/ai-draft-full-1080ti-20261018"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    draft_rows = [
        json.loads(line) for line in args.draft.read_text(encoding="utf-8").splitlines() if line
    ]
    drafts = {row["video_id"]: row for row in draft_rows}
    selected = [row for row in source["records"] if row["subject_id"] in (1, 2, 3)]
    assert len(selected) == len(draft_rows) == len(drafts) == 123
    assert {row["video_id"] for row in selected} == set(drafts)
    batch = json.loads((args.batch / "report.json").read_text(encoding="utf-8"))
    assert batch["status"] == "passed" and len(batch["videos"]) == 123
    assert batch["manifest_sha256"] == sha256(args.source_manifest)
    assert all(row["status"] == "passed" for row in batch["videos"])
    assert {row["video_id"] for row in batch["videos"]} == set(drafts)

    derived_records = []
    frontend_rows = []
    for source_row in selected:
        video_id = source_row["video_id"]
        draft = drafts[video_id]
        assert draft["subject_id"] == source_row["subject_id"]
        assert draft["video_decision"] in ("fall", "not_fall")
        assert draft["rule_version"] == "v0.1-draft"
        item = dict(source_row)
        item["label"] = "fall" if draft["video_decision"] == "fall" else "adl"
        item["ai_draft_review_status"] = draft["review_status"]
        derived_records.append(item)
        event_path = args.batch / "events" / f"{video_id}.json"
        event_bundle = json.loads(event_path.read_text(encoding="utf-8"))
        assert event_bundle["video_id"] == video_id
        starts = sorted(event["start_time"] for event in event_bundle["events"])
        assert len(starts) == event_bundle["predicted_event_count"]
        frontend_rows.append(
            {
                "video_id": video_id,
                "subject_id": draft["subject_id"],
                "expected_fall": draft["video_decision"] == "fall",
                "predicted_fall": bool(starts),
                "predicted_event_count": len(starts),
                "event_start_seconds": starts,
                "first_event_start_seconds": starts[0] if starts else None,
                "draft_review_status": draft["review_status"],
            }
        )
    assert sum(row["predicted_event_count"] for row in frontend_rows) == 176
    derived = {
        **source,
        "records": derived_records,
        "manifest_kind": "AI_ASSISTED_DRAFT_S1_S3_ONLY",
        "formal_ground_truth": False,
        "draft_sha256": sha256(args.draft),
        "source_manifest_sha256": sha256(args.source_manifest),
    }
    manifest_path = args.output / "draft-manifest.json"
    write_json(manifest_path, derived)
    frontend_path = args.output / "small-frontend.json"
    write_json(
        frontend_path,
        {
            "validation_kind": "AI_ASSISTED_DRAFT_ALL_VIDEO_FRONTEND",
            "formal_ground_truth": False,
            "human_review_required": True,
            "model_variant": "small",
            "weights_sha256": batch["checkpoint_sha256"],
            "config_sha256": batch["config_sha256"],
            "pipeline_implementation_sha256": batch.get("pipeline_implementation_sha256"),
            "source_implementation_provenance_available": bool(
                batch.get("pipeline_implementation_sha256")
            ),
            "bundle_builder_implementation_sha256": pipeline_implementation_sha256(root),
            "source_batch_sha256": sha256(args.batch / "report.json"),
            "draft_sha256": sha256(args.draft),
            "derived_manifest_sha256": sha256(manifest_path),
            "rows": frontend_rows,
        },
    )
    print(
        json.dumps(
            {
                "manifest": str(manifest_path),
                "frontend_report": str(frontend_path),
                "videos": len(frontend_rows),
                "candidates": 176,
                "formal_ground_truth": False,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
