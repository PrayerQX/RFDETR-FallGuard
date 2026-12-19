from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from fallguard.alert import AlertManager
from fallguard.events.keyframes import BoundedFrameBuffer, BufferedFrame
from fallguard.exceptions import ProviderUnavailableError
from fallguard.factory import build_pipeline
from fallguard.schemas import (
    FallEvent,
    FrameMetadata,
    ImageRef,
    KeyframeRole,
    KeyframeSelection,
    MotionState,
    SemanticAssessment,
)
from fallguard.semantic.five_view import FiveViewConfirmation
from fallguard.semantic.providers.mock import MockProvider
from fallguard.semantic.router import SemanticReviewRouter


def build_fixture(config, tmp_path: Path):
    frame_buffer = BoundedFrameBuffer(config.event, config.privacy)
    key = ("video", "session", 1)
    for frame_id in range(31):
        frame_buffer.add(
            BufferedFrame(
                metadata=FrameMetadata(
                    frame_id=frame_id,
                    timestamp_seconds=frame_id / 10,
                    frame_width=100,
                    frame_height=100,
                    source_id=key[0],
                    session_id=key[1],
                ),
                image_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
                person_bboxes={key: (20, 20, 80, 80)},
            )
        )
    image = ImageRef(
        path=tmp_path / "person.jpg", sha256="0" * 64, width=10, height=10, kind="person_crop"
    )
    event = FallEvent(
        source_id=key[0],
        session_id=key[1],
        track_id=key[2],
        start_frame=20,
        start_time=2,
        keyframes=[
            KeyframeSelection(
                frame_id=fid,
                timestamp_seconds=fid / 10,
                role=role,
                reason="test",
                person_crop=image,
            )
            for fid, role in [
                (20, KeyframeRole.BEFORE),
                (25, KeyframeRole.DURING),
                (30, KeyframeRole.AFTER),
            ]
        ],
    )
    assess = SemanticAssessment(
        decision="fall",
        confidence=0.9,
        reason="first",
        provider="mock",
        model="mock",
        input_mode="images_and_text",
        latency_ms=0,
        schema_valid=True,
        provider_success=True,
    )
    alert = AlertManager(config.alert).decide(event, MotionState.FALLING, assess)
    sem = config.semantic.model_copy(
        update={"provider": "mock", "allow_mock": True, "max_images": 5}
    )
    return frame_buffer, event, alert, SemanticReviewRouter(sem, {"mock": MockProvider("not_fall")})


def add_frame(buffer, frame_id):
    buffer.add(
        BufferedFrame(
            metadata=FrameMetadata(
                frame_id=frame_id,
                timestamp_seconds=frame_id / 10,
                frame_width=100,
                frame_height=100,
                source_id="video",
                session_id="session",
            ),
            image_bgr=np.zeros((100, 100, 3), dtype=np.uint8),
        )
    )


def test_five_view_waits_for_future_frame_and_can_reject_fall(development_config, tmp_path):
    buffer, event, alert, router = build_fixture(development_config, tmp_path)
    captured = []
    original = router.providers["mock"].review

    def review(request):
        captured.append(request)
        return original(request)

    router.providers["mock"].review = review
    verifier = FiveViewConfirmation(tmp_path)
    assert verifier.schedule(event, alert, buffer)
    for fid in range(31, 45):
        add_frame(buffer, fid)
    assert verifier.ready(buffer, 4.4, router, AlertManager(development_config.alert)) == []
    add_frame(buffer, 45)
    completed = verifier.ready(buffer, 4.5, router, AlertManager(development_config.alert))
    assert len(completed) == 1 and not completed[0][1].should_alert
    assert completed[0][2].decision == "not_fall"
    assert len(captured[0].image_refs) == 5
    assert json.loads(captured[0].text_context)["image_timestamps_seconds"] == [
        0.5,
        2.0,
        2.5,
        3.0,
        4.5,
    ]
    assert event.metadata["five_view_status"] == "verified"
    assert Path(event.metadata["five_view_after_path"]).is_file()


def test_five_view_end_of_clip_with_no_future_preserves_original_alert(
    development_config, tmp_path
):
    buffer, event, alert, router = build_fixture(development_config, tmp_path)
    verifier = FiveViewConfirmation(tmp_path)
    assert verifier.schedule(event, alert, buffer)
    completed = verifier.ready(
        buffer, 3.0, router, AlertManager(development_config.alert), force=True
    )
    assert len(completed) == 1 and completed[0][1].should_alert
    assert (
        completed[0][2] is None
        and event.metadata["five_view_status"] == "fallback_no_after_context"
    )


def test_five_view_provider_error_preserves_original_alert(development_config, tmp_path):
    buffer, event, alert, router = build_fixture(development_config, tmp_path)

    def fail(request):
        raise ProviderUnavailableError("test failure")

    router.providers["mock"].review = fail
    verifier = FiveViewConfirmation(tmp_path)
    assert verifier.schedule(event, alert, buffer)
    for fid in range(31, 46):
        add_frame(buffer, fid)
    completed = verifier.ready(buffer, 4.5, router, AlertManager(development_config.alert))
    assert len(completed) == 1 and completed[0][1].should_alert
    assert event.metadata["five_view_status"] == "fallback_provider_error"


def test_five_view_requires_explicit_scene_retention_and_five_images(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.semantic.five_view_confirmation_enabled = True
    config.semantic.max_images = 5
    config.privacy.retain_full_frames = False
    with pytest.raises(ValueError, match="full-scene"):
        build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    config.privacy.retain_full_frames = True
    config.semantic.max_images = 3
    with pytest.raises(ValueError, match="max_images"):
        build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)


def test_two_views_get_four_real_frames_before_lifting_gate(development_config, tmp_path):
    buffer, event, _, router = build_fixture(development_config, tmp_path)
    event.keyframes = event.keyframes[:2]
    config = development_config.alert.model_copy(update={"require_complete_views_for_alert": True})
    semantic = SemanticAssessment(
        decision="fall",
        confidence=0.9,
        reason="first",
        provider="mock",
        model="mock",
        input_mode="images_and_text",
        latency_ms=0,
        schema_valid=True,
        provider_success=True,
    )
    blocked = AlertManager(config).decide(event, MotionState.FALLING, semantic)
    assert not blocked.should_alert
    router.providers["mock"] = MockProvider("fall")
    requests = []
    original = router.providers["mock"].review

    def capture(request):
        requests.append(request)
        return original(request)

    router.providers["mock"].review = capture
    verifier = FiveViewConfirmation(tmp_path, allow_incomplete=True)
    assert verifier.schedule(event, blocked, buffer)
    for fid in range(31, 41):
        add_frame(buffer, fid)
    completed = verifier.ready(buffer, 4.0, router, AlertManager(config))
    assert len(completed) == 1 and completed[0][1].should_alert
    assert len(requests[0].image_refs) == 4
    assert event.metadata["context_view_count"] == 4
    assert json.loads(requests[0].text_context)["image_timestamps_seconds"] == [0.5, 2.0, 2.5, 4.0]


def test_incomplete_context_failure_keeps_gate_decision(development_config, tmp_path):
    buffer, event, _, router = build_fixture(development_config, tmp_path)
    event.keyframes = event.keyframes[:2]
    config = development_config.alert.model_copy(update={"require_complete_views_for_alert": True})
    semantic = SemanticAssessment(
        decision="fall",
        confidence=0.9,
        reason="first",
        provider="mock",
        model="mock",
        input_mode="images_and_text",
        latency_ms=0,
        schema_valid=True,
        provider_success=True,
    )
    blocked = AlertManager(config).decide(event, MotionState.FALLING, semantic)
    verifier = FiveViewConfirmation(tmp_path, allow_incomplete=True)
    assert verifier.schedule(event, blocked, buffer)

    def fail(request):
        raise ProviderUnavailableError("test failure")

    router.providers["mock"].review = fail
    for fid in range(31, 41):
        add_frame(buffer, fid)
    completed = verifier.ready(buffer, 4.0, router, AlertManager(config))
    assert len(completed) == 1 and not completed[0][1].should_alert
    assert event.metadata["five_view_status"] == "fallback_provider_error"


def test_context_completion_survives_event_lifecycle_replacement(development_config, tmp_path):
    from fallguard.pipeline import PipelineResult

    _, event, alert, _ = build_fixture(development_config, tmp_path)
    current = event.model_copy(deep=True)
    current.metadata["closure_reason"] = "end_of_video"
    event.metadata.update({"five_view_status": "verified", "context_view_count": 4})
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    pipeline.event_manager._events[current.event_id] = current

    class Completed:
        def ready(self, *args, **kwargs):
            return [(event, alert, None)]

    pipeline._five_view = Completed()
    result = PipelineResult()
    pipeline._complete_five_view(4.0, result)
    assert result.events[0] is current
    assert current.metadata["five_view_status"] == "verified"
    assert current.metadata["context_view_count"] == 4
    assert current.metadata["closure_reason"] == "end_of_video"


def test_context_rejects_provider_that_cannot_accept_every_image(development_config, tmp_path):
    buffer, event, alert, router = build_fixture(development_config, tmp_path)
    provider = router.providers["mock"]
    provider.capabilities = provider.capabilities.model_copy(update={"max_images": 3})
    verifier = FiveViewConfirmation(tmp_path)
    assert verifier.schedule(event, alert, buffer)
    for fid in range(31, 46):
        add_frame(buffer, fid)
    completed = verifier.ready(buffer, 4.5, router, AlertManager(development_config.alert))
    assert len(completed) == 1 and completed[0][1].should_alert
    assert completed[0][2] is None
    assert event.metadata["five_view_status"] == "fallback_provider_error"
    assert "original alert retained" in completed[0][1].reasons[-1]


def test_context_all_images_guard_can_use_capable_fallback(development_config, tmp_path):
    buffer, event, alert, router = build_fixture(development_config, tmp_path)
    primary = router.providers["mock"]
    primary.capabilities = primary.capabilities.model_copy(update={"max_images": 3})
    router.providers["fallback"] = MockProvider("not_fall")
    router.config = router.config.model_copy(
        update={"allow_fallback": True, "fallback_providers": ["fallback"]}
    )
    verifier = FiveViewConfirmation(tmp_path)
    assert verifier.schedule(event, alert, buffer)
    for fid in range(31, 46):
        add_frame(buffer, fid)
    completed = verifier.ready(buffer, 4.5, router, AlertManager(development_config.alert))
    assert len(completed) == 1 and not completed[0][1].should_alert
    assert completed[0][2].fallback_reason == "mock: provider cannot accept all required images"


def build_joint(config, tmp_path):
    from fallguard.pipeline import PipelineResult

    buffer, event, _, router = build_fixture(config, tmp_path)
    config.semantic = router.config.model_copy(
        update={
            "five_view_confirmation_enabled": True,
            "incomplete_context_confirmation_enabled": True,
        }
    )
    config.alert.require_complete_views_for_alert = True
    config.alert.alert_on_semantic_fall = True
    config.privacy.retain_full_frames = True
    pipe = build_pipeline(
        config,
        with_real_frontend=False,
        keyframe_output_dir=tmp_path,
        scene_after_seconds=0.35,
        joint_complete_views=True,
    )
    pipe.frame_buffer = buffer
    pipe.event_manager._events[event.event_id] = event
    calls = []
    service = pipe.semantic_router.providers["mock"]
    service.decision = "fall"
    old = service.review

    def observe(request):
        calls.append(request)
        return old(request)

    service.review = observe
    return pipe, event, PipelineResult(), calls


def test_complete_joint_review_one_call_in_time_order(development_config, tmp_path):
    pipe, event, result, calls = build_joint(development_config, tmp_path)
    pipe._review_event(event, 3.0, result)
    assert not result.alerts and not calls and not result.semantic_assessments
    for i in range(31, 34):
        add_frame(pipe.frame_buffer, i)
        pipe._complete_five_view(i / 10, result)
    assert not calls
    add_frame(pipe.frame_buffer, 34)
    pipe._complete_five_view(3.4, result)
    assert len(calls) == 1 and calls[0].require_all_images
    assert len(calls[0].image_refs) == 5
    times = json.loads(calls[0].text_context)["image_timestamps_seconds"]
    assert times[:4] == [0.5, 2, 2.5, 3] and 3.3 <= times[4] <= 3.4
    assert "three_view_decision" not in event.metadata
    assert len(result.alerts) == 1 and result.alerts[0].should_alert
    pipe._complete_five_view(4.0, result, force=True)
    assert len(result.alerts) == len(calls) == 1


def test_joint_at_end_only_uses_available_images(development_config, tmp_path):
    pipe, event, result, calls = build_joint(development_config, tmp_path)
    pipe._review_event(event, 3.0, result)
    pipe._complete_five_view(3.0, result, force=True)
    assert len(calls) == 1 and len(calls[0].image_refs) == 3
    assert len(result.alerts) == 1 and result.alerts[0].should_alert
    assert event.metadata["five_view_status"] == "fallback_no_after_context"
    assert not pipe._five_view.pending


def test_joint_uses_core_only_when_no_earlier_scene(development_config, tmp_path):
    pipe, event, result, calls = build_joint(development_config, tmp_path)
    while pipe.frame_buffer._frames[0].metadata.frame_id < 20:
        pipe.frame_buffer._frames.popleft()
    pipe._review_event(event, 3.0, result)
    assert len(calls) == 1 and len(calls[0].image_refs) == 3
    assert event.metadata["five_view_status"] == "fallback_no_before_context"
    assert len(result.alerts) == 1 and result.alerts[0].should_alert


@pytest.mark.parametrize("prior", ["fall", "not_fall", "uncertain"])
def test_joint_incomplete_pair_retains_both_gates(development_config, tmp_path, prior):
    pipe, event, result, calls = build_joint(development_config, tmp_path)
    event.keyframes = event.keyframes[1:]
    pipe.semantic_router.providers["mock"].decision = prior
    pipe._review_event(event, 3.0, result)
    assert len(calls) == 1 and len(calls[0].image_refs) == 2
    assert not any(d.should_alert for d in result.alerts)
    add_frame(pipe.frame_buffer, 34)
    pipe._complete_five_view(3.4, result)
    assert len(result.alerts) == 1
    assert result.alerts[0].should_alert == (prior == "fall")
    assert [len(c.image_refs) for c in calls] == ([2, 4] if prior == "fall" else [2])
    if prior == "fall":
        assert calls[1].require_all_images


def test_joint_no_success_never_promotes_an_alarm(development_config, tmp_path):
    pipe, event, result, _calls = build_joint(development_config, tmp_path)

    def fail(request):
        raise ProviderUnavailableError("offline")

    pipe.semantic_router.providers["mock"].review = fail
    pipe._review_event(event, 3, result)
    add_frame(pipe.frame_buffer, 34)
    pipe._complete_five_view(3.4, result)
    assert len(result.alerts) == 1 and not result.alerts[0].should_alert
    assert not result.semantic_assessments
    assert event.metadata["five_view_status"] == "fallback_provider_error"
    assert "manual review" in result.alerts[0].reasons[-1]


@pytest.mark.parametrize("offset", [float("nan"), float("inf"), 0, -1.0])
def test_reject_invalid_confirmation_offset(tmp_path, offset):
    with pytest.raises(ValueError, match="positive future interval"):
        FiveViewConfirmation(tmp_path, after_seconds=offset)
