from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from fallguard.readiness import project_readiness


@pytest.fixture
def local_device(monkeypatch) -> None:
    monkeypatch.setattr(
        "fallguard.readiness.inspect_device",
        lambda: SimpleNamespace(as_dict=lambda: {"resolved": "cpu", "cuda_available": False}),
    )


@pytest.mark.unit
def test_readiness_handles_a_checkout_without_local_data(tmp_path, local_device) -> None:
    report = project_readiness(tmp_path)
    assert report["research_status"] == "MISSING_ANNOTATION_INPUTS"
    assert report["network_or_paid_call_performed"] is False
    assert report["quality_checks"]["status"] == "NOT_RUN"


@pytest.mark.unit
def test_readiness_exposes_version_conflicts_without_rewriting_labels(
    tmp_path, local_device
) -> None:
    video = {
        "video_id": "subject-1/adl/01",
        "subject_id": 1,
        "relative_path": "Subject 1/ADL/01.mp4",
        "total_frames": 100,
        "fps": 25,
        "duration_seconds": 4,
        "reviewer": "fixture-reviewer",
        "reviewed_at": "2026-10-22",
        "review_status": "reviewed",
        "watched_full_video": True,
        "video_decision": "not_fall",
        "event_count": 0,
        "confirmed_event_count": 0,
        "rule_version": "v0.1-draft",
        "scoreable_event_main": True,
        "annotation_provenance": "AI_ASSISTED_DRAFT",
        "human_review_completed": False,
    }
    manifest_path = tmp_path / "data/processed/gmdcsa24/manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "video_id": video["video_id"],
                        "subject_id": 1,
                        "relative_path": video["relative_path"],
                        "frames": 100,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    source = tmp_path / "data/annotations/gmdcsa24-recovery-v2"
    snapshot = tmp_path / "artifacts/ai-assistance/20261017/development-snapshot"
    before = {}
    for directory, confirmed in ((source, False), (snapshot, True)):
        directory.mkdir(parents=True)
        for name, rows in (
            ("video_reviews.jsonl", [{**video, "human_review_completed": confirmed}]),
            ("ground_truth_events.jsonl", []),
            ("uncertain_segments.jsonl", []),
        ):
            path = directory / name
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode("utf-8")
            path.write_bytes(payload)
            before[path] = payload
    release = snapshot.parent / "review_signoff.template.json"
    release.write_text(json.dumps({"status": "draft"}), encoding="utf-8")

    report = project_readiness(tmp_path)

    assert report["research_status"] == "BLOCKED_LABEL_REVIEW"
    assert report["annotations"]["source"]["human_confirmed_video_records"] == 0
    assert report["annotations"]["development_snapshot"]["human_confirmed_video_records"] == 1
    difference = report["source_snapshot_comparison"]["video_reviews.jsonl"]
    assert difference["status"] == "DIFFERENT"
    assert difference["changed_fields"] == {"human_review_completed": 1}
    assert report["source_snapshot_comparison"]["automatic_merge_performed"] is False
    assert all(path.read_bytes() == payload for path, payload in before.items())
    assert json.loads(release.read_text(encoding="utf-8")) == {"status": "draft"}


@pytest.mark.unit
def test_readiness_reports_invalid_annotation_json(tmp_path, local_device) -> None:
    for relative in (
        "data/annotations/gmdcsa24-recovery-v2",
        "artifacts/ai-assistance/20261017/development-snapshot",
    ):
        directory = tmp_path / relative
        directory.mkdir(parents=True)
        (directory / "video_reviews.jsonl").write_text("broken json", encoding="utf-8")
    report = project_readiness(tmp_path)
    assert report["source_snapshot_comparison"]["video_reviews.jsonl"]["status"] == "INVALID_INPUTS"
