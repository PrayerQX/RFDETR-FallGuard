from __future__ import annotations

import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import pytest

from fallguard.evaluation.annotations import (
    audit_annotations,
    human_confirmed,
    read_jsonl,
    require_reviewed_release,
    sha256,
    valid_frame_interval,
)

SPEC = importlib.util.spec_from_file_location(
    "evaluate_reviewed_events",
    Path(__file__).resolve().parents[1] / "scripts/evaluate_reviewed_events.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
pytestmark = pytest.mark.unit


@pytest.fixture
def records():
    video = {
        "video_id": "subject-1/fall/01",
        "subject_id": 1,
        "relative_path": "Subject 1/Fall/01.mp4",
        "total_frames": 100,
        "fps": 25,
        "duration_seconds": 4,
        "reviewer": "human",
        "reviewed_at": "2026-10-18",
        "review_status": "reviewed",
        "watched_full_video": True,
        "video_decision": "fall",
        "event_count": 1,
        "confirmed_event_count": 1,
        "rule_version": "v1.0",
        "scoreable_event_main": True,
    }
    negative = {
        **video,
        "video_id": "subject-1/adl/01",
        "relative_path": "Subject 1/ADL/01.mp4",
        "video_decision": "not_fall",
        "event_count": 0,
        "confirmed_event_count": 0,
    }
    event = {
        "ground_truth_event_id": "g1",
        "video_id": video["video_id"],
        "person_local_id": "person-1",
        "start_frame": 20,
        "end_frame_exclusive": 40,
        "boundary_uncertain": False,
        "onset_observable": True,
        "left_censored": False,
        "right_censored": False,
        "reviewer": "human",
        "reviewed_at": "2026-10-18",
        "rule_version": "v1.0",
    }
    videos = [video, negative]
    manifest = [
        {
            "video_id": v["video_id"],
            "subject_id": v["subject_id"],
            "frames": 100,
            "relative_path": v["relative_path"],
        }
        for v in videos
    ]
    return videos, [event], manifest


def write_release(tmp_path, records):
    videos, events, manifest = records
    for name, rows in (
        ("video_reviews.jsonl", videos),
        ("ground_truth_events.jsonl", events),
        ("uncertain_segments.jsonl", []),
    ):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (tmp_path / "annotation_rules.md").write_text("Frozen v1.0", encoding="utf-8")
    release = {
        "status": "approved",
        "signed_by": "human",
        "signed_at": "2026-10-18",
        "label_version": "labels-v1",
        "rule_version": "v1.0",
        "included_video_ids": [v["video_id"] for v in videos],
        "excluded_videos": {},
        "sha256": {p.name: sha256(p) for p in tmp_path.iterdir()},
    }
    return manifest, release


def test_ai_draft_is_not_human_review(records):
    videos, events, manifest = records
    events[0].update(annotation_provenance="AI_ASSISTED_DRAFT", human_review_completed=False)
    audit = audit_annotations(videos, events, manifest)
    assert audit["issues_by_code"]["event_not_human_confirmed"] == 1
    assert audit["issues_by_code"]["scoreable_flag_conflict"] == 1
    assert not human_confirmed(events[0])


def test_ai_draft_requires_explicit_human_confirmation(records):
    row = records[0][0]
    row["annotation_provenance"] = "AI_ASSISTED_DRAFT"
    assert not human_confirmed(row, video=True)
    row["human_review_completed"] = True
    assert human_confirmed(row, video=True)


def test_scope_duplicates_counts_and_uncertainty_are_reported(records):
    videos, events, manifest = records
    videos += [deepcopy(videos[0]), {**videos[0], "video_id": "subject-4/fall/01", "subject_id": 4}]
    videos[1]["confirmed_event_count"] = 1
    audit = audit_annotations(
        videos,
        events,
        manifest,
        [{"video_id": videos[0]["video_id"], "review_status": "needs_adjudication"}],
    )
    for code in (
        "duplicate_video_id",
        "outside_development_scope",
        "confirmed_count_mismatch",
        "unresolved_segment",
    ):
        assert code in audit["issues_by_code"]
    assert audit["development_video_records"] == 2


@pytest.mark.parametrize(
    "start,end,valid",
    [
        (0, 100, True),
        (0, 101, False),
        (20, 20, False),
        (-1, 20, False),
        (None, 20, False),
        (True, 20, False),
        (1.5, 20, False),
    ],
)
def test_half_open_frame_boundaries(start, end, valid):
    assert valid_frame_interval(start, end, 100) is valid


def test_release_rejects_draft_stale_hash_and_ai_events(tmp_path, records):
    manifest, release = write_release(tmp_path, records)
    assert len(require_reviewed_release(tmp_path, manifest, release)[0]) == 2
    release["status"] = "draft"
    with pytest.raises(ValueError, match="Human-approved"):
        require_reviewed_release(tmp_path, manifest, release)
    release["status"] = "approved"
    events = records[1]
    events[0]["boundary_uncertain"] = True
    path = tmp_path / "ground_truth_events.jsonl"
    path.write_text(json.dumps(events[0]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        require_reviewed_release(tmp_path, manifest, release)
    release["sha256"][path.name] = sha256(path)
    with pytest.raises(ValueError, match="still require review"):
        require_reviewed_release(tmp_path, manifest, release)


def test_release_cannot_silently_drop_negative_videos(tmp_path, records):
    manifest, release = write_release(tmp_path, records)
    release["included_video_ids"] = release["included_video_ids"][:1]
    with pytest.raises(ValueError, match="partition"):
        require_reviewed_release(tmp_path, manifest, release)


def test_jsonl_rejects_non_object(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_jsonl(path)


def test_review_date_before_ai_draft_is_flagged(records):
    videos, events, manifest = records
    videos[0].update(human_review_completed=True, ai_reviewed_at="2026-10-19")
    assert (
        "review_date_precedes_ai_draft"
        in audit_annotations(videos, events, manifest)["issues_by_code"]
    )


def test_prediction_coverage_and_person_mapping(records):
    videos, events, _ = records
    bundle = {
        "processed_video_ids": [v["video_id"] for v in videos],
        "predictions": [
            {
                "event_id": "p1",
                "video_id": videos[0]["video_id"],
                "person_local_id": "person-2",
                "start_frame": 20,
                "end_frame_exclusive": 40,
            }
        ],
    }
    result = MODULE.evaluate(videos, events, bundle, temporal_iou_min=0.3)
    assert result["true_positive_events"] == 0
    assert result["f1"] == 0
    assert result["video_specificity"] == 1
    bundle["processed_video_ids"].pop()
    with pytest.raises(ValueError, match="coverage"):
        MODULE.evaluate(videos, events, bundle, temporal_iou_min=0.3)


def test_duplicate_predictions_count_as_false_positive(records):
    videos, events, _ = records
    predicted = {
        "event_id": "p1",
        "video_id": videos[0]["video_id"],
        "person_local_id": "person-1",
        "start_frame": 22,
        "end_frame_exclusive": 40,
    }
    bundle = {
        "processed_video_ids": [v["video_id"] for v in videos],
        "predictions": [predicted, {**predicted, "event_id": "p2"}],
    }
    result = MODULE.evaluate(videos, events, bundle, temporal_iou_min=0.3)
    assert result["true_positive_events"] == 1
    assert result["false_positive_events"] == 1
    assert result["matches"][0]["onset_error_frames"] == 2
    assert result["alert_delay_seconds"] is None


def test_missing_predicted_endpoint_stays_in_scope_as_unmatched(records):
    videos, events, _ = records
    bundle = {
        "processed_video_ids": [v["video_id"] for v in videos],
        "predictions": [],
        "incomplete_predictions": [
            {
                "event_id": "p-no-end",
                "video_id": videos[0]["video_id"],
                "person_local_id": "person-1",
                "start_frame": 20,
                "end_frame_exclusive": None,
                "endpoint_status": "unavailable",
            }
        ],
    }
    result = MODULE.evaluate(videos, events, bundle, temporal_iou_min=0.3)
    assert result["true_positive_events"] == 0
    assert result["false_positive_events"] == 1
    assert result["false_negative_events"] == 1
    assert result["incomplete_prediction_count"] == 1
    assert result["scored_video_count"] == 2


def test_excluded_predictions_and_duration_are_excluded_together(records):
    videos, _events, _ = records
    extra = {
        "event_id": "outside",
        "video_id": videos[0]["video_id"],
        "person_local_id": "person-1",
        "start_frame": 20,
        "end_frame_exclusive": 40,
    }
    bundle = {"processed_video_ids": [v["video_id"] for v in videos], "predictions": [extra]}
    result = MODULE.evaluate(videos[1:], [], bundle, temporal_iou_min=0.3)
    assert result["scored_duration_seconds"] == 4
    assert result["false_positive_events"] == 0
    assert result["ignored_prediction_count_outside_scored_videos"] == 1
    assert result["recall"] is None


def test_scoreable_with_unresolved_segment_is_rejected(tmp_path, records):
    videos, _, _ = records
    videos[0]["uncertain_segments"] = [{"review_status": "needs_adjudication"}]
    manifest, release = write_release(tmp_path, records)
    with pytest.raises(ValueError, match="still require review"):
        require_reviewed_release(tmp_path, manifest, release)
