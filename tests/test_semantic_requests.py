from __future__ import annotations

import copy
import json

import numpy as np
import pytest

from fallguard.schemas import FrameMetadata, ImageRef
from fallguard.semantic.requests import candidate_request
from fallguard.video import write_image


@pytest.fixture
def candidate(tmp_path):
    path = tmp_path / "person.jpg"
    digest = write_image(path, np.zeros((12, 8, 3), dtype=np.uint8))
    reference = ImageRef(path=path, sha256=digest, width=8, height=12, kind="person_crop")
    return {
        "video_id": "clip",
        "track_id": 5,
        "event_start_seconds": 1.0,
        "expected_semantic_decision_weak": "secret_label",
        "images": {
            role: {
                "frame_id": index,
                "timestamp_seconds": float(index),
                "person_crop": reference.model_dump(mode="json"),
            }
            for index, role in enumerate(("before", "during", "after"))
        },
    }


@pytest.mark.unit
@pytest.mark.parametrize("missing", ["before", "after", "during"])
def test_requests_allow_missing_views_and_hide_weak_labels(candidate, missing):
    del candidate["images"][missing]
    request = candidate_request(candidate)
    context = json.loads(request.text_context)
    assert context["missing_image_roles"] == [missing]
    assert len(request.image_refs) == 2
    assert "secret_label" not in request.text_context
    assert request.event.track_id == 5
    assert request.cloud_image_consent is False


@pytest.mark.unit
def test_legacy_repeated_boundary_is_not_presented_as_motion(candidate):
    candidate["images"]["before"] = copy.deepcopy(candidate["images"]["during"])
    request = candidate_request(candidate)
    assert json.loads(request.text_context)["image_order"] == ["during", "after"]
    candidate["keyframe_person_binding"] = "source_session_track"
    with pytest.raises(ValueError, match="chronological roles"):
        candidate_request(candidate)


@pytest.mark.unit
def test_tampered_images_fail_before_inference(candidate):
    path = candidate["images"]["during"]["person_crop"]["path"]
    from pathlib import Path

    Path(path).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        candidate_request(candidate)


@pytest.mark.unit
def test_no_retained_images_is_an_error(candidate):
    for view in candidate["images"].values():
        view["person_crop"]["retained"] = False
    with pytest.raises(ValueError, match="no retained"):
        candidate_request(candidate)


@pytest.mark.unit
@pytest.mark.parametrize("timestamp", [float("nan"), float("inf"), float("-inf")])
def test_business_metadata_rejects_nonfinite_timestamps(timestamp):
    with pytest.raises(ValueError):
        FrameMetadata(
            frame_id=0,
            timestamp_seconds=timestamp,
            frame_width=8,
            frame_height=12,
            source_id="clip",
            session_id="run",
        )
