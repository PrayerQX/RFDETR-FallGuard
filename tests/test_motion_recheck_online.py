from __future__ import annotations

import numpy as np
import pytest

from fallguard.alert import AlertManager
from fallguard.events.keyframes import BoundedFrameBuffer, BufferedFrame
from fallguard.events.motion_recheck import MotionRecheck
from fallguard.factory import build_pipeline
from fallguard.schemas import (
    FallEvent,
    FrameMetadata,
    ImageRef,
    KeyframeRole,
    KeyframeSelection,
    MotionState,
    SemanticAssessment,
    TrackedDetection,
)


def test_motion_recheck_is_causal_tracked_and_does_not_repeat(development_config, tmp_path):
    config = development_config.event.model_copy(update={"motion_recheck_threshold": 0.1})
    buffer = BoundedFrameBuffer(config, development_config.privacy)
    collector = MotionRecheck(config, development_config.privacy, tmp_path)
    key = ("video", "session", 7)
    parent = FallEvent(
        source_id=key[0], session_id=key[1], track_id=key[2], start_frame=0, start_time=0
    )
    completed = []
    for frame_id in range(16):
        now = frame_id / 10
        frame = BufferedFrame(
            metadata=FrameMetadata(
                frame_id=frame_id,
                timestamp_seconds=now,
                frame_width=100,
                frame_height=100,
                source_id=key[0],
                session_id=key[1],
            ),
            image_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
            person_bboxes={key: (30, 30, 70, 70)},
            motion_scores={key: 0.3 if frame_id >= 3 else 0.0},
        )
        buffer.add(frame)
        completed.extend(collector.update(buffer, frame, [parent]))
        if now < 1.3:
            assert not completed
    assert len(completed) == 1
    event = completed[0]
    assert event.status.value == "window_closed"
    assert event.end_frame == event.keyframes[-1].frame_id
    assert event.metadata["parent_event_id"] == parent.event_id
    assert [x.role.value for x in event.keyframes] == ["before", "during", "after"]
    assert event.keyframes[0].timestamp_seconds < event.start_time
    assert event.keyframes[-1].timestamp_seconds >= event.start_time + 0.75
    assert len({x.frame_id for x in event.keyframes}) == 3
    assert all(x.person_crop and x.person_crop.path.exists() for x in event.keyframes)
    assert event.keyframes[0].person_crop.width == 80


def test_motion_recheck_does_not_trigger_without_matching_active_track(
    development_config, tmp_path
):
    config = development_config.event
    buffer = BoundedFrameBuffer(config, development_config.privacy)
    collector = MotionRecheck(config, development_config.privacy, tmp_path)
    key = ("video", "session", 7)
    other = FallEvent(
        source_id="video", session_id="session", track_id=8, start_frame=0, start_time=0
    )
    for frame_id in range(20):
        frame = BufferedFrame(
            metadata=FrameMetadata(
                frame_id=frame_id,
                timestamp_seconds=frame_id / 10,
                frame_width=100,
                frame_height=100,
                source_id=key[0],
                session_id=key[1],
            ),
            image_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
            person_bboxes={key: (10, 10, 50, 90)},
            motion_scores={key: 0.2},
        )
        buffer.add(frame)
        assert collector.update(buffer, frame, [other]) == []
    assert collector.events == []


def test_motion_recheck_does_not_invent_after_view_at_end_of_clip(development_config, tmp_path):
    config = development_config.event
    buffer = BoundedFrameBuffer(config, development_config.privacy)
    collector = MotionRecheck(config, development_config.privacy, tmp_path)
    key = ("video", "session", 7)
    parent = FallEvent(
        source_id=key[0], session_id=key[1], track_id=key[2], start_frame=0, start_time=0
    )
    for frame_id in range(7):
        frame = BufferedFrame(
            metadata=FrameMetadata(
                frame_id=frame_id,
                timestamp_seconds=frame_id / 10,
                frame_width=100,
                frame_height=100,
                source_id=key[0],
                session_id=key[1],
            ),
            image_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
            person_bboxes={key: (10, 10, 50, 90)},
            motion_scores={key: 0.2 if frame_id >= 3 else 0.0},
        )
        buffer.add(frame)
        assert collector.update(buffer, frame, [parent]) == []
    assert collector.events == []


def test_motion_recheck_requires_permission_to_retain_person_crops(development_config, tmp_path):
    privacy = development_config.privacy.model_copy(update={"retain_person_crops": False})
    with pytest.raises(ValueError, match="require retained person crops"):
        MotionRecheck(development_config.event, privacy, tmp_path)


def test_enabled_pipeline_reviews_new_motion_with_the_semantic_provider(
    development_config, tmp_path
):
    config = development_config.model_copy(deep=True)
    config.event.motion_recheck_enabled = True
    config.event.motion_recheck_threshold = 0.1
    config.temporal.smoothing_window = 1
    config.temporal.confirm_on_lying_posture = True
    config.detector.posture_groups["lying"] = ["lying"]
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    observed = []
    for frame_id in range(18):
        metadata = FrameMetadata(
            frame_id=frame_id,
            timestamp_seconds=frame_id / 10,
            frame_width=100,
            frame_height=100,
            source_id="video",
            session_id="session",
        )
        y = 20 if frame_id < 4 else 35
        tracked = TrackedDetection(
            **metadata.model_dump(),
            track_id=7,
            class_id=1,
            class_name="lying",
            confidence=0.9,
            bbox_xyxy=(20, y, 80, y + 40),
        )
        result = pipeline.process_tracked(
            np.zeros((100, 100, 3), dtype=np.uint8), metadata, [tracked]
        )
        observed.extend(result.alerts)
    final = pipeline.finish()
    observed.extend(final.alerts)
    rechecks = [e for e in final.events if e.metadata.get("candidate_kind") == "motion_recheck"]
    assert len(rechecks) == 1
    match = [alert for alert in observed if alert.event_id == rechecks[0].event_id]
    assert len(match) == 1 and match[0].semantic_assessment is not None
    assert [frame.role.value for frame in rechecks[0].keyframes] == ["before", "during", "after"]
    pipeline.close()


def test_three_view_gate_preserves_qwen_evidence_but_blocks_incomplete_alerts(
    development_config, tmp_path
):
    event = FallEvent(
        source_id="video", session_id="session", track_id=1, start_frame=0, start_time=0
    )
    image = ImageRef(
        path=tmp_path / "x.jpg", sha256="0" * 64, width=1, height=1, kind="person_crop"
    )

    def view(role, frame_id):
        return KeyframeSelection(
            role=role,
            frame_id=frame_id,
            timestamp_seconds=frame_id / 10,
            reason="test",
            person_crop=image,
        )

    assessment = SemanticAssessment(
        decision="fall",
        confidence=0.9,
        reason="test",
        provider="mock",
        model="mock",
        input_mode="images_and_text",
        latency_ms=0,
        schema_valid=True,
        provider_success=True,
    )
    config = development_config.alert.model_copy(update={"require_complete_views_for_alert": True})
    manager = AlertManager(config)
    event.keyframes = [view(KeyframeRole.DURING, 3), view(KeyframeRole.AFTER, 5)]
    incomplete = manager.decide(event, MotionState.FALLING, assessment)
    assert not incomplete.should_alert
    assert incomplete.semantic_assessment.decision == "fall"
    assert any("requires review" in reason for reason in incomplete.reasons)
    event.keyframes.insert(0, view(KeyframeRole.BEFORE, 1))
    assert manager.decide(event, MotionState.FALLING, assessment).should_alert
    event.keyframes[0] = view(KeyframeRole.BEFORE, 4)
    assert not manager.decide(event, MotionState.FALLING, assessment).should_alert
