from __future__ import annotations

import numpy as np

from fallguard.events.fall_end import FallEndEstimator
from fallguard.factory import build_pipeline
from fallguard.pipeline import PipelineResult
from fallguard.schemas import AlertDecision, FallEvent, MotionState, TrackedDetection


def observation(
    frame: int, *, x: float = 20, y: float = 30, posture: str = "lying", track: int = 1
):
    return TrackedDetection(
        frame_id=frame,
        timestamp_seconds=frame / 10,
        bbox_xyxy=(x, y, x + 40, y + 20),
        frame_width=100,
        frame_height=100,
        class_id=0,
        class_name=posture,
        confidence=0.9,
        source_id="video",
        session_id="run",
        track_id=track,
    )


def event(event_id="parent", track=1, parent=None):
    return FallEvent(
        event_id=event_id,
        source_id="video",
        session_id="run",
        track_id=track,
        start_frame=0,
        start_time=0,
        metadata={"parent_event_id": parent} if parent else {},
    )


def test_estimator_waits_and_records_first_stable_frame_without_closing_event(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for f in range(1, 6):
        estimator.update([e], [observation(f)])
        assert "fall_end_frame_exclusive_estimate" not in e.metadata
    assert estimator.update([e], [observation(6)]) == [e]
    assert e.metadata["fall_end_frame_exclusive_estimate"] == 1
    assert e.metadata["fall_end_confirmed_at_frame"] == 6
    assert e.end_frame is None
    assert estimator.update([e], [observation(7)]) == []


def test_midpoint_endpoint_uses_confirmed_stability_window(development_config):
    config = development_config.model_copy(deep=True)
    config.event.fall_end_estimate_position = "stable_midpoint"
    estimator = FallEndEstimator(config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for frame in range(1, 7):
        estimator.update([e], [observation(frame)])
    assert e.metadata["fall_end_stable_start_frame"] == 1
    assert e.metadata["fall_end_frame_exclusive_estimate"] == 4
    assert e.metadata["fall_end_confirmed_at_frame"] == 6


def test_estimator_resets_after_disappearance_and_does_not_use_other_track(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for f in range(1, 4):
        estimator.update([e], [observation(f)])
    estimator.update([e], [observation(4, track=2)])
    for f in range(5, 9):
        estimator.update([e], [observation(f)])
    estimator.mark_unavailable(e)
    assert e.metadata["fall_end_estimate_status"] == "unavailable"
    assert "fall_end_frame_exclusive_estimate" not in e.metadata


def test_motion_or_upright_posture_resets_stability(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for f in range(1, 5):
        estimator.update([e], [observation(f)])
    estimator.update([e], [observation(5, x=40)])
    estimator.update([e], [observation(6, posture="standing")])
    estimator.update([e], [observation(7, posture="lying", x=40, y=20)])
    for f in range(8, 14):
        estimator.update([e], [observation(f, x=40)])
    assert e.metadata["fall_end_frame_exclusive_estimate"] == 8


def test_stationary_low_posture_without_downward_motion_has_no_estimate(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    for f in range(15):
        estimator.update([e], [observation(f)])
    estimator.mark_unavailable(e)
    assert e.metadata["fall_end_estimate_status"] == "unavailable"
    assert "fall_end_frame_exclusive_estimate" not in e.metadata


def test_gap_after_initial_observation_cannot_be_used_as_motion(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for frame in range(6, 13):
        estimator.update([e], [observation(frame, y=30)])
    estimator.mark_unavailable(e)
    assert e.metadata["fall_end_estimate_status"] == "unavailable"


def test_gap_equal_to_configured_limit_tolerates_float_rounding(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.update([e], [observation(0, y=20)])
    for frame in (2, 4, 6, 8):
        estimator.update([e], [observation(frame, y=30)])
    assert e.metadata["fall_end_estimate_status"] == "estimated"
    assert e.metadata["fall_end_frame_exclusive_estimate"] == 2


def test_reactivated_episode_clears_old_unavailable_reason(development_config):
    estimator = FallEndEstimator(development_config.event, {"lying"})
    e = event()
    estimator.mark_unavailable(e)
    estimator.update([e], [observation(0, y=20)])
    for frame in range(1, 7):
        estimator.update([e], [observation(frame)])
    assert e.metadata["fall_end_estimate_status"] == "estimated"
    assert "fall_end_estimate_reason" not in e.metadata


def test_pipeline_emits_endpoint_snapshot_before_clip_end(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.event.fall_end_estimation_enabled = True
    config.temporal.confirm_on_lying_posture = True
    config.semantic.provider = "none"
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    snapshots = []
    for frame in range(7):
        obs = observation(frame, y=20 if frame == 0 else 30)
        metadata = {
            key: getattr(obs, key)
            for key in (
                "frame_id",
                "timestamp_seconds",
                "frame_width",
                "frame_height",
                "source_id",
                "session_id",
            )
        }
        from fallguard.schemas import FrameMetadata

        result = pipeline.process_tracked(
            np.zeros((100, 100, 3), dtype=np.uint8), FrameMetadata(**metadata), [obs]
        )
        snapshots.extend(
            e for e in result.events if e.metadata.get("fall_end_estimate_status") == "estimated"
        )
    assert len(snapshots) == 1
    assert snapshots[0].metadata["fall_end_frame_exclusive_estimate"] == 1
    assert snapshots[0].end_frame is None
    pipeline.close()


def test_episode_dedup_keeps_first_positive_and_allows_new_episodes(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    result = PipelineResult()

    def decision(e, positive=True):
        return AlertDecision(
            event_id=e.event_id,
            should_alert=positive,
            reasons=["review"],
            temporal_state=MotionState.LYING,
        )

    parent = event()
    child = event("child", parent="parent")
    new = event("new")
    pipeline._append_alert(parent, decision(parent, False), result)
    pipeline._append_alert(child, decision(child), result)
    pipeline._append_alert(parent, decision(parent), result)
    pipeline._append_alert(new, decision(new), result)
    assert [a.should_alert for a in result.alerts] == [False, True, False, True]
    assert result.alerts[2].suppressed_duplicate_of_event_id == "child"
    assert result.alerts[2].reasons[0] == "review"


def test_dedup_does_not_merge_different_tracks_or_sessions(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    result = PipelineResult()
    for e in [event(), event("other-track", track=2, parent="parent")]:
        alert = AlertDecision(
            event_id=e.event_id,
            should_alert=True,
            reasons=["review"],
            temporal_state=MotionState.LYING,
        )
        pipeline._append_alert(e, alert, result)
    assert [a.should_alert for a in result.alerts] == [True, True]


def test_cross_track_identity_switch_suppresses_and_borrows_endpoint(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    config.alert.deduplicate_cross_track_identity_switch = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    first, successor = event("first", track=1), event("successor", track=2)
    first.start_frame = 5
    first.start_time = 0.5
    successor.start_frame = 6
    successor.start_time = 0.6
    pipeline.event_manager._events[first.event_id] = first
    pipeline.event_manager._events[successor.event_id] = successor
    for frame in range(4, 8):
        pipeline.track_manager.update([observation(frame, track=1), observation(frame, track=2)])

    result = PipelineResult()
    for e in (first, successor):
        pipeline._append_alert(
            e,
            AlertDecision(
                event_id=e.event_id,
                should_alert=True,
                reasons=["review"],
                temporal_state=MotionState.LYING,
            ),
            result,
        )
    assert [alert.should_alert for alert in result.alerts] == [True, False]
    assert result.alerts[1].suppressed_duplicate_of_event_id == first.event_id
    successor.metadata.update(
        {
            "fall_end_estimate_status": "estimated",
            "fall_end_frame_exclusive_estimate": 12,
            "fall_end_confirmed_at_frame": 16,
        }
    )
    pipeline._propagate_cross_track_endpoints()
    assert first.metadata["fall_end_frame_exclusive_estimate"] == 12
    assert first.metadata["fall_end_borrowed_from_event_id"] == successor.event_id


def test_cross_track_guard_keeps_spatially_distinct_people_and_later_fall(
    development_config, tmp_path
):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    config.alert.deduplicate_cross_track_identity_switch = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    first, other, later = (
        event("first", track=1),
        event("other", track=2),
        event("later", track=3),
    )
    for e, frame in ((first, 5), (other, 6), (later, 20)):
        e.start_frame = frame
        e.start_time = frame / 10
        pipeline.event_manager._events[e.event_id] = e
    for frame in range(4, 8):
        pipeline.track_manager.update(
            [
                observation(frame, track=1),
                observation(frame, track=2, x=60),
                observation(frame, track=3),
            ]
        )
    result = PipelineResult()
    for e in (first, other, later):
        pipeline._append_alert(
            e,
            AlertDecision(
                event_id=e.event_id,
                should_alert=True,
                reasons=["review"],
                temporal_state=MotionState.LYING,
            ),
            result,
        )
    assert [alert.should_alert for alert in result.alerts] == [True, True, True]


def test_new_motion_after_stability_keeps_alert(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    parent = event()
    parent.metadata["fall_end_estimate_status"] = "estimated"
    parent.metadata["fall_end_confirmed_at_frame"] = 10
    pipeline.event_manager._events[parent.event_id] = parent
    child = event("after-stability", parent="parent")
    child.start_frame = 15
    result = PipelineResult()
    for e in (parent, child):
        alert = AlertDecision(
            event_id=e.event_id,
            should_alert=True,
            reasons=["review"],
            temporal_state=MotionState.LYING,
        )
        pipeline._append_alert(e, alert, result)
    assert [a.should_alert for a in result.alerts] == [True, True]
    assert "possible separate event" in result.alerts[-1].reasons[-1]


def test_estimator_confirmation_drives_post_stability_alert_protection(
    development_config, tmp_path
):
    config = development_config.model_copy(deep=True)
    config.event.fall_end_estimation_enabled = True
    config.alert.deduplicate_episode_alerts = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    parent = event()
    pipeline.event_manager._events[parent.event_id] = parent
    assert pipeline._fall_end is not None
    pipeline._fall_end.update([parent], [observation(0, y=20)])
    for frame in range(1, 7):
        pipeline._fall_end.update([parent], [observation(frame)])
    assert parent.metadata["fall_end_confirmed_at_frame"] == 6

    result = PipelineResult()
    at_confirmation = event("at-confirmation", parent="parent")
    at_confirmation.start_frame = 6
    after_confirmation = event("after-confirmation", parent="parent")
    after_confirmation.start_frame = 7
    for candidate in (parent, at_confirmation, after_confirmation):
        alert = AlertDecision(
            event_id=candidate.event_id,
            should_alert=True,
            reasons=["review"],
            temporal_state=MotionState.LYING,
        )
        pipeline._append_alert(candidate, alert, result)
    assert [alert.should_alert for alert in result.alerts] == [True, False, True]
    assert result.alerts[1].suppressed_duplicate_of_event_id == parent.event_id
    assert "possible separate event" in result.alerts[2].reasons[-1]


def test_missing_parent_does_not_suppress_alert(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    config.alert.deduplicate_episode_alerts = True
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=tmp_path)
    parent, child = event(), event("child", parent="parent")
    result = PipelineResult()
    for e in (parent, child):
        alert = AlertDecision(
            event_id=e.event_id,
            should_alert=True,
            reasons=["review"],
            temporal_state=MotionState.LYING,
        )
        pipeline._append_alert(e, alert, result)
    assert [a.should_alert for a in result.alerts] == [True, True]
    assert "parent association unavailable" in result.alerts[-1].reasons[-1]
