"""Read-only project readiness and label-version diagnostics; never arbitrate labels."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from fallguard.device import inspect_device
from fallguard.evaluation.annotations import (
    audit_annotations,
    read_jsonl,
    require_reviewed_release,
    sha256,
)

ANNOTATION_FILES = ("video_reviews.jsonl", "ground_truth_events.jsonl", "uncertain_segments.jsonl")


def annotation_summary(directory: Path, manifest: list[dict[str, Any]]) -> dict[str, Any]:
    missing = [name for name in ANNOTATION_FILES if not (directory / name).is_file()]
    if missing:
        return {"status": "MISSING_INPUTS", "path": str(directory), "missing_files": missing}
    development_ids = {row["video_id"] for row in manifest if row["subject_id"] in (1, 2, 3)}
    rows = [read_jsonl(directory / name) for name in ANNOTATION_FILES]
    selected = [[row for row in group if row.get("video_id") in development_ids] for group in rows]
    audit = audit_annotations(selected[0], selected[1], manifest, selected[2])
    return {
        "status": "REVIEW_REQUIRED" if audit["issues"] else "RECORDS_CONSISTENT_RELEASE_REQUIRED",
        "path": str(directory),
        "scope": "S1-S3 development only",
        "sha256": {name: sha256(directory / name) for name in ANNOTATION_FILES},
        **{
            key: audit[key]
            for key in (
                "expected_videos",
                "development_video_records",
                "human_confirmed_video_records",
                "development_event_records",
                "recorded_review_status",
                "issues_by_code",
            )
        },
        "missing_event_video_ids": [
            row["video_id"] for row in audit["issues"] if row["code"] == "fall_without_event"
        ],
        "content_review_video_ids": [
            row["video_id"] for row in audit["video_queue"] if row["needs_content_review"]
        ],
    }


def compare_annotation_versions(source: Path, snapshot: Path) -> dict[str, Any]:
    comparisons: dict[str, Any] = {}
    for name, identity in (
        ("video_reviews.jsonl", "video_id"),
        ("ground_truth_events.jsonl", "ground_truth_event_id"),
    ):
        if not (source / name).is_file() or not (snapshot / name).is_file():
            comparisons[name] = {"status": "MISSING_INPUTS"}
            continue
        try:
            by_version = [
                {
                    row[identity]: row
                    for row in read_jsonl(directory / name)
                    if str(row.get("video_id", "")).startswith(
                        ("subject-1/", "subject-2/", "subject-3/")
                    )
                }
                for directory in (source, snapshot)
            ]
        except (OSError, ValueError, KeyError) as exc:
            comparisons[name] = {"status": "INVALID_INPUTS", "reason": str(exc)}
            continue
        left, right = by_version
        changed = []
        fields: Counter[str] = Counter()
        for key in sorted(left.keys() & right.keys()):
            differences = [
                field
                for field in left[key].keys() | right[key].keys()
                if left[key].get(field) != right[key].get(field)
            ]
            if differences:
                changed.append(key)
                fields.update(differences)
        comparisons[name] = {
            "status": "DIFFERENT" if changed or left.keys() != right.keys() else "MATCH",
            "source_count": len(left),
            "snapshot_count": len(right),
            "source_only_ids": sorted(left.keys() - right.keys()),
            "snapshot_only_ids": sorted(right.keys() - left.keys()),
            "changed_record_ids": changed,
            "changed_fields": dict(fields),
        }
    comparisons["automatic_merge_performed"] = False
    return comparisons


def project_readiness(root: Path, *, release_path: Path | None = None) -> dict[str, Any]:
    root = root.resolve()
    source = root / "data/annotations/gmdcsa24-recovery-v2"
    snapshot = root / "artifacts/ai-assistance/20261017/development-snapshot"
    manifest_path = root / "data/processed/gmdcsa24/manifest.json"
    release_path = (
        release_path or root / "artifacts/ai-assistance/20261017/review_signoff.template.json"
    )
    report: dict[str, Any] = {
        "report_kind": "LOCAL_PROJECT_READINESS",
        "root": str(root),
        "device": inspect_device().as_dict(),
        "network_or_paid_call_performed": False,
        "annotation_or_model_write_performed": False,
        "quality_checks": {"status": "NOT_RUN"},
        "optional_cloud_tests_required_for_local_qwen": False,
        "research_status": "MISSING_ANNOTATION_INPUTS",
        "checkpoints": {
            variant: (root / f"checkpoints/{variant}/checkpoint_best_total.pth").is_file()
            for variant in ("nano", "small")
        },
        "local_qwen_present": (root / "weights/vlm/Qwen3.5-4B/config.json").is_file(),
        "source_snapshot_comparison": compare_annotation_versions(source, snapshot),
        "s4_materials_present_independence_requires_audit": any(
            (root / f"artifacts/manual-frame-review/{name}").is_dir()
            for name in ("batch-s4", "batch-s4-adl")
        ),
    }
    if not manifest_path.is_file():
        report["missing_manifest"] = str(manifest_path)
        return report
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))["records"]
        report["annotations"] = {
            "source": annotation_summary(source, manifest),
            "development_snapshot": annotation_summary(snapshot, manifest),
        }
        if not release_path.is_file():
            raise ValueError("No human-signed label release is available")
        release = json.loads(release_path.read_text(encoding="utf-8-sig"))
        videos, events, excluded = require_reviewed_release(snapshot, manifest, release)
        report["label_release"] = {
            "status": "READY",
            "path": str(release_path),
            "sha256": sha256(release_path),
            "videos": len(videos),
            "events": len(events),
            "excluded_video_ids": excluded,
        }
        report["research_status"] = "LABEL_RELEASE_READY_EXPERIMENTS_PENDING"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report["research_status"] = "BLOCKED_LABEL_REVIEW"
        report["label_release"] = {"status": "BLOCKED_LABEL_REVIEW", "reason": str(exc)}
    return report
