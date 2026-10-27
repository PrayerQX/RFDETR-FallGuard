from __future__ import annotations

import json

import numpy as np
import pytest

from fallguard.factory import build_pipeline
from fallguard.schemas import EventStatus, FrameMetadata, TrackedDetection


@pytest.mark.integration
def test_end_of_video_reviews_last_frame_event_once(development_config, tmp_path) -> None:
    config = development_config.model_copy(deep=True)
    config.temporal.candidate_on_lying_posture = True
    config.temporal.confirm_on_lying_posture = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    for frame_id, posture in enumerate(["standing", "lying"]):
        metadata = FrameMetadata(
            frame_id=frame_id,
            timestamp_seconds=frame_id * 0.2,
            frame_width=100,
            frame_height=100,
            source_id="clip",
            session_id="session",
        )
        observation = TrackedDetection(
            **metadata.model_dump(),
            track_id=1,
            class_id=0,
            class_name=posture,
            confidence=0.9,
            bbox_xyxy=(10, 60, 90, 90) if posture == "lying" else (40, 10, 60, 90),
        )
        result = pipeline.process_tracked(
            np.zeros((100, 100, 3), dtype=np.uint8), metadata, [observation]
        )
        assert result.semantic_assessments == []

    final = pipeline.finish()

    assert len(final.events) == len(final.alerts) == len(final.semantic_assessments) == 1
    event = final.events[0]
    assert event.status == EventStatus.TRUNCATED
    assert event.end_frame == 1 and event.end_time == 0.2
    assert event.metadata["right_censored"] is True
    assert pipeline.event_manager.active_events() == []
    assert [item.role.value for item in event.keyframes] == ["before", "during"]
    context = json.loads(pipeline._event_context(event))
    assert context["missing_image_roles"] == ["after"]
    again = pipeline.finish()
    assert again.events == again.alerts == again.semantic_assessments == []
    with pytest.raises(RuntimeError, match="finished"):
        pipeline.process_tracked(np.zeros((100, 100, 3), dtype=np.uint8), metadata, [])


@pytest.mark.unit
def test_finishing_an_empty_video_creates_no_event(development_config, tmp_path) -> None:
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    result = pipeline.finish()
    assert result.events == result.alerts == result.semantic_assessments == []


@pytest.mark.unit
def test_finish_does_not_promote_an_unconfirmed_candidate(development_config, tmp_path) -> None:
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    metadata = FrameMetadata(
        frame_id=0,
        timestamp_seconds=0,
        frame_width=100,
        frame_height=100,
        source_id="clip",
        session_id="session",
    )
    observation = TrackedDetection(
        **metadata.model_dump(),
        track_id=1,
        class_id=1,
        class_name="falling",
        confidence=0.9,
        bbox_xyxy=(10, 60, 90, 90),
    )
    pipeline.process_tracked(np.zeros((100, 100, 3), dtype=np.uint8), metadata, [observation])
    assert pipeline.finish().events == []
