from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from fallguard.config import AppConfig
from fallguard.events.keyframes import BoundedFrameBuffer, BufferedFrame
from fallguard.factory import build_pipeline
from fallguard.schemas import (
    FallEvent,
    FrameMetadata,
    MotionState,
    SemanticAssessment,
    SemanticReviewRequest,
    TrackedDetection,
    TransitionRecord,
)
from fallguard.semantic.providers.mock import MockProvider

pytestmark = pytest.mark.unit

TARGET = ("source", "session", 7)
DISTRACTOR = ("source", "session", 99)


def buffered_frame(
    frame_id: int,
    *,
    motion: float = 0.0,
    distractor_motion: float = 0.0,
    target_visible: bool = True,
    source_id: str = "source",
    session_id: str = "session",
) -> BufferedFrame:
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    image[:, :50] = (0, 0, 255)
    image[:, 50:] = (0, 255, 0)
    boxes = {DISTRACTOR: (5.0, 10.0, 25.0, 90.0)}
    if target_visible:
        boxes[TARGET] = (60.0, 10.0, 80.0, 90.0)
    return BufferedFrame(
        metadata=FrameMetadata(
            frame_id=frame_id,
            timestamp_seconds=float(frame_id),
            frame_width=100,
            frame_height=100,
            source_id=source_id,
            session_id=session_id,
        ),
        image_bgr=image,
        person_bboxes=boxes,
        motion_scores={TARGET: motion, DISTRACTOR: distractor_motion},
    )


def event(*, start: int = 2, anchor: int = 3) -> FallEvent:
    return FallEvent(
        track_id=7,
        source_id="source",
        session_id="session",
        start_frame=start,
        start_time=float(start),
        metadata={"lying_started_at_seconds": float(anchor)},
    )


def test_keyframes_exclude_motion_before_and_after_the_event(
    development_config: AppConfig, tmp_path: Path
) -> None:
    buffer = BoundedFrameBuffer(development_config.event, development_config.privacy)
    for frame_id, motion in enumerate([100.0, 0.0, 2.0, 8.0, 20.0, 200.0]):
        buffer.add(buffered_frame(frame_id, motion=motion))

    selected = buffer.select_and_persist(event(), tmp_path)

    assert [(item.role.value, item.frame_id) for item in selected] == [
        ("before", 1),
        ("during", 3),
        ("after", 4),
    ]
    assert selected[1].score == 8.0
    assert [item.timestamp_seconds for item in selected] == [1.0, 3.0, 4.0]


@pytest.mark.parametrize(
    ("frames", "start", "anchor", "expected_roles"),
    [
        ([0], 0, 0, ["during"]),
        ([0, 1], 0, 1, ["during"]),
        ([0, 1], 2, 2, ["before"]),
        ([3, 4], 1, 2, ["after"]),
        ([], 1, 2, []),
    ],
)
def test_missing_windows_are_not_filled_with_other_roles(
    development_config: AppConfig,
    tmp_path: Path,
    frames: list[int],
    start: int,
    anchor: int,
    expected_roles: list[str],
) -> None:
    buffer = BoundedFrameBuffer(development_config.event, development_config.privacy)
    for frame_id in frames:
        buffer.add(buffered_frame(frame_id))

    selected = buffer.select_and_persist(event(start=start, anchor=anchor), tmp_path)

    assert [item.role.value for item in selected] == expected_roles
    assert len({item.frame_id for item in selected}) == len(selected)


def test_zero_offsets_still_produce_distinct_chronological_frames(
    development_config: AppConfig, tmp_path: Path
) -> None:
    config = development_config.event.model_copy(
        update={"before_offset_seconds": 0.0, "after_offset_seconds": 0.0}
    )
    buffer = BoundedFrameBuffer(config, development_config.privacy)
    for frame_id in range(4):
        buffer.add(buffered_frame(frame_id))

    selected = buffer.select_and_persist(event(start=1, anchor=2), tmp_path)

    assert [item.frame_id for item in selected] == [0, 2, 3]


def test_evicted_before_frame_is_reported_as_missing(
    development_config: AppConfig, tmp_path: Path
) -> None:
    config = development_config.event.model_copy(update={"ring_buffer_frames": 2})
    buffer = BoundedFrameBuffer(config, development_config.privacy)
    for frame_id in range(4):
        buffer.add(buffered_frame(frame_id))

    selected = buffer.select_and_persist(event(start=1, anchor=2), tmp_path)

    assert [(item.role.value, item.frame_id) for item in selected] == [
        ("during", 2),
        ("after", 3),
    ]


@pytest.mark.parametrize(
    ("source_id", "session_id"), [("other-source", "session"), ("source", "other-session")]
)
def test_keyframes_do_not_reuse_a_track_from_another_source_or_session(
    development_config: AppConfig, tmp_path: Path, source_id: str, session_id: str
) -> None:
    buffer = BoundedFrameBuffer(development_config.event, development_config.privacy)
    buffer.add(buffered_frame(0, source_id=source_id, session_id=session_id))
    buffer.add(buffered_frame(1))
    buffer.add(buffered_frame(2))

    selected = buffer.select_and_persist(event(start=1, anchor=1), tmp_path)

    assert [item.role.value for item in selected] == ["during", "after"]
    assert [item.frame_id for item in selected] == [1, 2]


def test_missing_target_person_never_uses_another_persons_box(
    development_config: AppConfig, tmp_path: Path
) -> None:
    buffer = BoundedFrameBuffer(development_config.event, development_config.privacy)
    for frame_id in range(5):
        buffer.add(buffered_frame(frame_id, target_visible=frame_id not in (1, 3)))

    selected = buffer.select_and_persist(event(start=2, anchor=2), tmp_path)

    assert [item.frame_id for item in selected] == [0, 2, 4]
    for item in selected:
        assert item.person_crop is not None
        crop = cv2.imdecode(
            np.frombuffer(item.person_crop.path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert crop is not None
        assert crop.shape[:2] == (80, 20)
        assert crop[:, :, 1].mean() > 250
        assert crop[:, :, 2].mean() < 5


def test_during_motion_score_belongs_to_the_event_person(
    development_config: AppConfig, tmp_path: Path
) -> None:
    buffer = BoundedFrameBuffer(development_config.event, development_config.privacy)
    for frame_id in range(5):
        buffer.add(
            buffered_frame(
                frame_id,
                motion=4.0 if frame_id == 2 else 1.0,
                distractor_motion=1000.0 if frame_id == 3 else 0.0,
            )
        )

    selected = buffer.select_and_persist(event(), tmp_path)

    assert selected[1].role.value == "during"
    assert selected[1].frame_id == 2
    assert selected[1].score == 4.0


def test_no_event_person_produces_no_keyframes_even_when_full_frames_are_enabled(
    development_config: AppConfig, tmp_path: Path
) -> None:
    privacy = development_config.privacy.model_copy(update={"retain_full_frames": True})
    buffer = BoundedFrameBuffer(development_config.event, privacy)
    for frame_id in range(5):
        buffer.add(buffered_frame(frame_id, target_visible=False))

    assert buffer.select_and_persist(event(), tmp_path) == []
    assert list(tmp_path.iterdir()) == []


class RecordingProvider(MockProvider):
    def __init__(self) -> None:
        super().__init__()
        self.requests: list[SemanticReviewRequest] = []

    def review(self, request: SemanticReviewRequest) -> SemanticAssessment:
        self.requests.append(request)
        return super().review(request)


@pytest.mark.integration
@pytest.mark.parametrize("event_frame", [0, 2])
def test_pipeline_keeps_person_identity_and_describes_only_available_images(
    development_config: AppConfig, tmp_path: Path, event_frame: int
) -> None:
    config = development_config.model_copy(deep=True)
    config.temporal.candidate_on_lying_posture = True
    config.temporal.confirm_on_lying_posture = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    provider = RecordingProvider()
    pipeline.semantic_router.providers["mock"] = provider
    for frame_id in range(7):
        frame = buffered_frame(frame_id)
        metadata = frame.metadata.model_copy(update={"timestamp_seconds": frame_id * 0.25})
        people = []
        for track_id in [99, 7] if frame_id % 2 == 0 else [7, 99]:
            lying = track_id == 7 and frame_id >= event_frame
            people.append(
                TrackedDetection(
                    **metadata.model_dump(),
                    track_id=track_id,
                    bbox_xyxy=(55.0, 65.0, 95.0, 85.0)
                    if lying
                    else frame.person_bboxes[("source", "session", track_id)],
                    class_id=2 if lying else 0,
                    class_name="lying" if lying else "standing",
                    confidence=0.99,
                )
            )
        pipeline.process_tracked(frame.image_bgr, metadata, people)

    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.event.track_id == 7
    expected_roles = ["during", "after"] if event_frame == 0 else ["before", "during", "after"]
    assert [item.role.value for item in request.event.keyframes] == expected_roles
    context = json.loads(request.text_context)
    assert context["image_order"] == expected_roles
    assert context["missing_image_roles"] == (["before"] if event_frame == 0 else [])
    timestamps = [item.timestamp_seconds for item in request.event.keyframes]
    assert timestamps == sorted(set(timestamps))
    for reference in request.image_refs:
        crop = cv2.imdecode(
            np.frombuffer(reference.path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR
        )
        assert crop is not None
        assert crop[:, :, 1].mean() > 250
        assert crop[:, :, 2].mean() < 5


@pytest.mark.integration
def test_pipeline_does_not_call_semantics_without_event_person_images(
    development_config: AppConfig, tmp_path: Path
) -> None:
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    provider = RecordingProvider()
    pipeline.semantic_router.providers["mock"] = provider
    pipeline.event_manager.on_transition(
        TransitionRecord(
            track_id=7,
            source_id="source",
            session_id="session",
            frame_id=0,
            timestamp_seconds=0.0,
            previous_state=MotionState.UPRIGHT,
            next_state=MotionState.LYING,
            reason="test directly confirmed event",
        )
    )
    frame = buffered_frame(1, target_visible=False)

    result = pipeline.process_tracked(frame.image_bgr, frame.metadata, [])

    assert provider.requests == []
    assert result.semantic_assessments == []
    assert len(result.alerts) == 1
    assert result.alerts[0].should_alert is False
    assert "no successful schema-valid semantic assessment" in result.alerts[0].reasons
