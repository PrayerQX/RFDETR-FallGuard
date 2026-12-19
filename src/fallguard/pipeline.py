"""End-to-end orchestration with an explicit mock-free production surface."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fallguard.alert import AlertManager, has_complete_views
from fallguard.detection.base import Detector
from fallguard.events.cross_track import identity_switch_at_onset
from fallguard.events.fall_end import FallEndEstimator
from fallguard.events.keyframes import BoundedFrameBuffer, BoundingBox, BufferedFrame, TrackKey
from fallguard.events.manager import EventManager
from fallguard.events.motion_recheck import MotionRecheck
from fallguard.exceptions import FallGuardError, ProviderUnavailableError
from fallguard.schemas import (
    AlertDecision,
    Detection,
    FallEvent,
    FrameMetadata,
    MotionState,
    SemanticAssessment,
    SemanticReviewRequest,
    TrackedDetection,
    TransitionRecord,
)
from fallguard.semantic.five_view import FiveViewConfirmation
from fallguard.semantic.requests import event_context
from fallguard.semantic.router import SemanticReviewRouter
from fallguard.temporal.features import TemporalFeatureExtractor, initial_feature
from fallguard.temporal.state_machine import TemporalStateMachine
from fallguard.timing import TimingCollector
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.tracking.manager import TrackManager

LOGGER = logging.getLogger(__name__)
AblationMode = Literal["detector_only", "detector_tracking", "temporal", "full"]


@dataclass
class PipelineResult:
    detections: list[Detection] = field(default_factory=list)
    tracked_detections: list[TrackedDetection] = field(default_factory=list)
    transitions: list[TransitionRecord] = field(default_factory=list)
    events: list[FallEvent] = field(default_factory=list)
    semantic_assessments: list[SemanticAssessment] = field(default_factory=list)
    alerts: list[AlertDecision] = field(default_factory=list)


class FallGuardPipeline:
    component_kind = "real"

    def __init__(
        self,
        *,
        detector: Detector | None,
        tracker: ByteTrackAdapter | None,
        track_manager: TrackManager,
        feature_extractor: TemporalFeatureExtractor,
        state_machine: TemporalStateMachine,
        event_manager: EventManager,
        semantic_router: SemanticReviewRouter,
        alert_manager: AlertManager,
        frame_buffer: BoundedFrameBuffer,
        keyframe_output_dir: str | Path,
        cloud_image_consent: bool = False,
        ablation_mode: AblationMode = "full",
        timing: TimingCollector | None = None,
        scene_after_seconds: float = 1.5,
        joint_complete_views: bool = False,
    ) -> None:
        self.detector = detector
        self.tracker = tracker
        self.track_manager = track_manager
        self.feature_extractor = feature_extractor
        self.state_machine = state_machine
        self.event_manager = event_manager
        self.semantic_router = semantic_router
        self.alert_manager = alert_manager
        self.frame_buffer = frame_buffer
        self.keyframe_output_dir = Path(keyframe_output_dir)
        self.cloud_image_consent = cloud_image_consent
        self.ablation_mode = ablation_mode
        self.timing = timing or TimingCollector()
        self._reviewed_event_ids: set[str] = set()
        self._last_metadata: FrameMetadata | None = None
        self._finished = False
        self._closed = False
        self._notified_episodes: dict[tuple[str, str, int, str], str] = {}
        self._notified_episode_roots: dict[str, str] = {}
        self._cross_track_endpoint_donors: dict[str, set[str]] = {}
        self._fall_end = (
            FallEndEstimator(
                frame_buffer.event_config,
                state_machine.posture_groups.get("fall", set())
                | state_machine.posture_groups.get("lying", set()),
            )
            if frame_buffer.event_config.fall_end_estimation_enabled
            else None
        )
        self._motion_recheck = (
            MotionRecheck(
                frame_buffer.event_config, frame_buffer.privacy_config, self.keyframe_output_dir
            )
            if frame_buffer.event_config.motion_recheck_enabled and ablation_mode == "full"
            else None
        )
        self._joint_complete_views = joint_complete_views
        self._five_view = None
        if joint_complete_views and not semantic_router.config.five_view_confirmation_enabled:
            raise ValueError("Joint review requires scene confirmation")
        if semantic_router.config.incomplete_context_confirmation_enabled and (
            not semantic_router.config.five_view_confirmation_enabled
            or not alert_manager.config.require_complete_views_for_alert
        ):
            raise ValueError(
                "incomplete context confirmation requires five-view and three-view gate"
            )
        if semantic_router.config.five_view_confirmation_enabled:
            if semantic_router.config.provider == "none" or semantic_router.config.max_images < 5:
                raise ValueError(
                    "five-view confirmation requires a semantic provider and max_images >= 5"
                )
            if not frame_buffer.privacy_config.retain_full_frames:
                raise ValueError("five-view confirmation requires retained full-scene thumbnails")
            self._five_view = FiveViewConfirmation(
                self.keyframe_output_dir,
                allow_incomplete=semantic_router.config.incomplete_context_confirmation_enabled,
                after_seconds=scene_after_seconds,
            )

    def process_frame(self, image_bgr: np.ndarray, metadata: FrameMetadata) -> PipelineResult:
        self._validate_frame(metadata)
        if self.detector is None or self.tracker is None:
            raise RuntimeError("real frame processing requires detector and tracker")
        with self.timing.time("detection"):
            detections = self.detector.predict_frame(image_bgr, metadata)
        if self.ablation_mode == "detector_only":
            self._accept_frame(metadata)
            return PipelineResult(detections=detections)
        with self.timing.time("tracking"):
            tracked = self.tracker.update(detections, metadata)
        if self.ablation_mode == "detector_tracking":
            self._accept_frame(metadata)
            return PipelineResult(detections=detections, tracked_detections=tracked)
        result = self.process_tracked(image_bgr, metadata, tracked)
        result.detections = detections
        return result

    def process_tracked(
        self,
        image_bgr: np.ndarray,
        metadata: FrameMetadata,
        tracked: list[TrackedDetection],
    ) -> PipelineResult:
        expected = metadata.model_dump()
        if any(
            any(getattr(item, key) != value for key, value in expected.items()) for item in tracked
        ):
            raise ValueError("tracked observations must match the supplied frame metadata")
        self._accept_frame(metadata)
        result = PipelineResult(tracked_detections=tracked)
        if self.ablation_mode in {"detector_only", "detector_tracking"}:
            return result
        person_bboxes: dict[TrackKey, BoundingBox] = {}
        motion_scores: dict[TrackKey, float] = {}
        with self.timing.time("temporal"):
            tracks = self.track_manager.update(tracked)
            for track in tracks:
                current = track.observations[-1]
                key = (current.source_id, current.session_id, current.track_id)
                if len(track.observations) == 1:
                    features = initial_feature(current)
                else:
                    features = self.feature_extractor.compute(track.observations[-2], current)
                    features = self.feature_extractor.smoothed(features, key)
                person_bboxes[key] = current.bbox_xyxy
                motion_scores[key] = abs(features.vertical_speed_frame_height_per_second)
                transition = self.state_machine.update(current, features)
                if transition is not None:
                    result.transitions.append(transition)
                    event = self.event_manager.on_transition(transition)
                    if event is not None:
                        result.events.append(event)
            for expired in self.track_manager.expire(
                metadata.timestamp_seconds,
                self.state_machine.track_timeout_seconds,
            ):
                transition = self.state_machine.expire(
                    source_id=expired.source_id,
                    session_id=expired.session_id,
                    track_id=expired.track_id,
                    frame_id=metadata.frame_id,
                    now_seconds=metadata.timestamp_seconds,
                )
                if transition is not None:
                    result.transitions.append(transition)
                    event = self.event_manager.on_transition(transition)
                    if event is not None:
                        result.events.append(event)
        self.frame_buffer.add(
            BufferedFrame(
                metadata=metadata,
                image_bgr=image_bgr,
                person_bboxes=person_bboxes,
                motion_scores=motion_scores,
            )
        )
        for event in self.event_manager.tick(metadata.timestamp_seconds, metadata.frame_id):
            result.events.append(event)
        if self._fall_end is not None:
            for event in self.event_manager.all_events():
                if event.end_frame is not None:
                    self._fall_end.mark_unavailable(event)
            result.events.extend(self._fall_end.update(self.event_manager.active_events(), tracked))
        if self.ablation_mode == "full":
            self._review_ready_events(metadata.timestamp_seconds, result)
            if self._motion_recheck is not None:
                frame = self.frame_buffer._frames[-1]
                for event in self._motion_recheck.update(
                    self.frame_buffer, frame, self.event_manager.active_events()
                ):
                    result.events.append(event)
                    self._review_event(event, metadata.timestamp_seconds, result)
            self._complete_five_view(metadata.timestamp_seconds, result)
        return result

    def _accept_frame(self, metadata: FrameMetadata) -> None:
        self._validate_frame(metadata)
        self._last_metadata = metadata

    def _validate_frame(self, metadata: FrameMetadata) -> None:
        if self._finished or self._closed:
            raise RuntimeError("the clip is finished; create a new pipeline for another clip")
        if self._last_metadata is not None:
            previous = self._last_metadata
            if (metadata.source_id, metadata.session_id) != (
                previous.source_id,
                previous.session_id,
            ):
                raise ValueError("create a separate pipeline for each source and session")
            if (
                metadata.frame_id <= previous.frame_id
                or metadata.timestamp_seconds <= previous.timestamp_seconds
            ):
                raise ValueError("frame IDs and timestamps must strictly increase")

    def finish(self) -> PipelineResult:
        """Flush pending reviews using real buffered frames at end of a finite video."""
        if self._finished or self._closed:
            return PipelineResult()
        self._finished = True
        if self._last_metadata is None:
            return PipelineResult()
        self.event_manager.finish(self._last_metadata)
        if self._fall_end is not None:
            for event in self.event_manager.all_events():
                self._fall_end.mark_unavailable(event)
        result = PipelineResult()
        if self.ablation_mode == "full":
            self._review_ready_events(self._last_metadata.timestamp_seconds, result, force=True)
            self._complete_five_view(self._last_metadata.timestamp_seconds, result, force=True)
        self._propagate_cross_track_endpoints()
        result.events = self.all_events()
        return result

    def all_events(self) -> list[FallEvent]:
        """Return lifecycle events and any completed optional motion rechecks."""
        events = self.event_manager.all_events()
        if self._motion_recheck is not None:
            events.extend(self._motion_recheck.events)
        return events

    def close(self) -> None:
        """Release resources on success or failure without flushing or calling a provider."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.detector is not None:
                self.detector.close()
        finally:
            try:
                self.semantic_router.close()
            finally:
                self.frame_buffer.clear()

    def _review_ready_events(
        self, now_seconds: float, result: PipelineResult, *, force: bool = False
    ) -> None:
        candidates = self.event_manager.all_events()
        for event in candidates:
            if event.event_id in self._reviewed_event_ids:
                continue
            lying_at = event.metadata.get("lying_started_at_seconds")
            ready = (
                lying_at is not None
                and now_seconds
                >= float(lying_at) + self.frame_buffer.event_config.after_offset_seconds
            )
            ready = ready or event.end_time is not None
            if not ready and not force:
                continue
            with self.timing.time("keyframe"):
                keyframes = self.frame_buffer.select_and_persist(event, self.keyframe_output_dir)
                event = self.event_manager.add_keyframes(event.event_id, keyframes)
            self._review_event(event, now_seconds, result)
            self._reviewed_event_ids.add(event.event_id)

    def _review_event(self, event: FallEvent, now_seconds: float, result: PipelineResult) -> None:
        # A complete trajectory can be reviewed with its two scene frames in one call.
        # When an image is missing, keep the original preliminary vote and evidence gates.
        if (
            self._joint_complete_views
            and self._five_view is not None
            and has_complete_views(event)
            and self._five_view.schedule(
                event, None, self.frame_buffer, state=self._event_state(event)
            )
        ):
            self.timing.record(
                "event_trigger_video_time", max(0.0, now_seconds - event.start_time) * 1000.0
            )
            return
        self._review_core(event, now_seconds, result)

    def _review_core(
        self, event: FallEvent, now_seconds: float, result: PipelineResult, *, final: bool = False
    ) -> None:
        request = SemanticReviewRequest(
            event=event,
            text_context=self._event_context(event),
            image_refs=[
                reference
                for item in event.keyframes
                for reference in (item.person_crop or item.full_frame,)
                if reference is not None
            ],
            cloud_image_consent=self.cloud_image_consent,
        )
        semantic: SemanticAssessment | None = None
        try:
            if not request.image_refs and self.semantic_router.config.provider != "none":
                raise ProviderUnavailableError("no event-person keyframe images are available")
            if self.semantic_router.config.provider != "none":
                with self.timing.time("semantic"):
                    semantic = self.semantic_router.review(request)
                result.semantic_assessments.append(semantic)
        except FallGuardError as exc:
            LOGGER.warning(
                "semantic review unavailable: %s: %s",
                type(exc).__name__,
                exc,
                extra={"event_id": event.event_id, "stage": "semantic"},
            )
        temporal_state = self._event_state(event)
        with self.timing.time("alert"):
            alert = self.alert_manager.decide(event, temporal_state, semantic)
            incomplete_candidate = (
                self.semantic_router.config.incomplete_context_confirmation_enabled
                and semantic is not None
                and semantic.provider_success
                and semantic.schema_valid
                and semantic.decision == "fall"
                and self.alert_manager.config.alert_on_semantic_fall
                and sum(bool(f.person_crop or f.full_frame) for f in event.keyframes) == 2
            )
            if (
                not final
                and self._five_view is not None
                and (alert.should_alert or incomplete_candidate)
            ):
                if semantic is not None:
                    event.metadata["three_view_decision"] = semantic.decision
                    if semantic.confidence is not None:
                        event.metadata["three_view_confidence"] = semantic.confidence
                if self._five_view.schedule(event, alert, self.frame_buffer):
                    self.timing.record(
                        "event_trigger_video_time",
                        max(0.0, now_seconds - event.start_time) * 1000.0,
                    )
                    return
                event.metadata["five_view_status"] = "fallback_no_before_context"
                alert.reasons.append("five-view context unavailable; original alert retained")
            self._append_alert(event, alert, result)
        self.timing.record(
            "event_trigger_video_time",
            max(0.0, now_seconds - event.start_time) * 1000.0,
        )

    def _complete_five_view(
        self, now_seconds: float, result: PipelineResult, *, force: bool = False
    ) -> None:
        if self._five_view is None:
            return
        for event, alert, assessment in self._five_view.ready(
            self.frame_buffer, now_seconds, self.semantic_router, self.alert_manager, force=force
        ):
            try:
                current_event = self.event_manager.get(event.event_id)
            except KeyError:
                # Motion-recheck events are stored by the recheck component itself.
                current_event = event
            if current_event is not event:
                current_event.metadata.update(
                    {
                        key: value
                        for key, value in event.metadata.items()
                        if key.startswith(("five_view_", "three_view_"))
                        or key == "context_view_count"
                    }
                )
            event = current_event
            result.events.append(event)
            if alert is None:
                # Stream ended just after the final crop. Review the actual three images once.
                self._review_core(event, now_seconds, result, final=True)
                continue
            self._append_alert(event, alert, result)
            self.timing.record(
                "five_view_confirmation_video_time",
                max(0.0, now_seconds - event.start_time) * 1000.0,
            )
            if assessment is not None:
                result.semantic_assessments.append(assessment)

    def _append_alert(self, event: FallEvent, alert: AlertDecision, result: PipelineResult) -> None:
        if self.alert_manager.config.deduplicate_episode_alerts and alert.should_alert:
            parent = event.metadata.get("parent_event_id")
            episode_id = str(parent) if parent else event.event_id
            key = (event.source_id, event.session_id, event.track_id, episode_id)
            previous = self._notified_episodes.get(key)
            if previous is None:
                if self.alert_manager.config.deduplicate_cross_track_identity_switch:
                    duplicate = self._cross_track_duplicate(event)
                    if duplicate is not None:
                        previous_id, current_root_id = duplicate
                        self._notified_episodes[key] = previous_id
                        self._cross_track_endpoint_donors.setdefault(previous_id, set()).add(
                            current_root_id
                        )
                        alert = alert.model_copy(deep=True)
                        alert.should_alert = False
                        alert.suppressed_duplicate_of_event_id = previous_id
                        alert.reasons.append(
                            "same person supported by overlapping track boxes at event onset; "
                            "cross-track duplicate notification suppressed"
                        )
                        result.alerts.append(alert)
                        return
                self._notified_episodes[key] = event.event_id
                self._notified_episode_roots[event.event_id] = episode_id
            else:
                if parent:
                    try:
                        parent_event = self.event_manager.get(str(parent))
                    except KeyError:
                        parent_event = None
                    if parent_event is None or (
                        parent_event.source_id,
                        parent_event.session_id,
                        parent_event.track_id,
                    ) != (event.source_id, event.session_id, event.track_id):
                        alert = alert.model_copy(deep=True)
                        alert.reasons.append(
                            "parent association unavailable or inconsistent; notification retained"
                        )
                        result.alerts.append(alert)
                        return
                    stable_confirmed = parent_event.metadata.get("fall_end_confirmed_at_frame")
                    if type(stable_confirmed) is int and event.start_frame > stable_confirmed:
                        alert = alert.model_copy(deep=True)
                        alert.reasons.append(
                            "new motion after estimated stability; possible separate event, "
                            "notification retained"
                        )
                        result.alerts.append(alert)
                        return
                alert = alert.model_copy(deep=True)
                alert.should_alert = False
                alert.suppressed_duplicate_of_event_id = previous
                alert.reasons.append(
                    "duplicate positive within same tracked episode; notification suppressed"
                )
        result.alerts.append(alert)

    def _cross_track_duplicate(self, event: FallEvent) -> tuple[str, str] | None:
        parent = event.metadata.get("parent_event_id")
        current_root_id = str(parent) if parent else event.event_id
        try:
            current = self.event_manager.get(current_root_id)
        except KeyError:
            return None
        current_track = self.track_manager.get(
            current.source_id, current.session_id, current.track_id
        )
        if current_track is None:
            return None
        for previous_id, previous_root_id in self._notified_episode_roots.items():
            previous = self.event_manager.get(previous_root_id)
            if (
                (previous.source_id, previous.session_id) != (current.source_id, current.session_id)
                or previous.track_id == current.track_id
                or abs(previous.start_time - current.start_time) > 0.25
            ):
                continue
            previous_track = self.track_manager.get(
                previous.source_id, previous.session_id, previous.track_id
            )
            if previous_track is not None and identity_switch_at_onset(
                previous_track, current_track, max(previous.start_time, current.start_time)
            ):
                return previous_id, current_root_id
        return None

    def _propagate_cross_track_endpoints(self) -> None:
        for first_alert_id, donor_ids in self._cross_track_endpoint_donors.items():
            root_id = self._notified_episode_roots[first_alert_id]
            original = self.event_manager.get(root_id)
            if original.metadata.get("fall_end_estimate_status") == "estimated":
                continue
            for donor_id in donor_ids:
                donor = self.event_manager.get(donor_id)
                if donor.metadata.get("fall_end_estimate_status") != "estimated":
                    continue
                for name in (
                    "fall_end_estimate_status",
                    "fall_end_frame_exclusive_estimate",
                    "fall_end_estimate_timestamp_seconds",
                    "fall_end_stable_start_frame",
                    "fall_end_confirmed_at_frame",
                    "fall_end_estimate_method",
                ):
                    if name in donor.metadata:
                        original.metadata[name] = donor.metadata[name]
                original.metadata.pop("fall_end_estimate_reason", None)
                original.metadata["fall_end_borrowed_from_event_id"] = donor_id
                break

    @staticmethod
    def _event_context(event: FallEvent) -> str:
        return event_context(event)

    def _event_state(self, event: FallEvent) -> MotionState:
        track = self.track_manager.get(event.source_id, event.session_id, event.track_id)
        if track is None or not track.observations:
            return MotionState.RESOLVED
        return self.state_machine.state_for(track.observations[-1])


def append_jsonl(path: str | Path, records: list[Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as stream:
        for record in records:
            if hasattr(record, "model_dump_json"):
                stream.write(record.model_dump_json() + "\n")
            else:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
