"""End-to-end orchestration with an explicit mock-free production surface."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from fallguard.alert import AlertManager
from fallguard.detection.base import Detector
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
        self._motion_recheck = (
            MotionRecheck(
                frame_buffer.event_config, frame_buffer.privacy_config, self.keyframe_output_dir
            )
            if frame_buffer.event_config.motion_recheck_enabled and ablation_mode == "full"
            else None
        )
        self._five_view = None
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
        result = PipelineResult()
        if self.ablation_mode == "full":
            self._review_ready_events(self._last_metadata.timestamp_seconds, result, force=True)
            self._complete_five_view(self._last_metadata.timestamp_seconds, result, force=True)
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
            if self._five_view is not None and (alert.should_alert or incomplete_candidate):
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
            result.alerts.append(alert)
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
            result.alerts.append(alert)
            self.timing.record(
                "five_view_confirmation_video_time",
                max(0.0, now_seconds - event.start_time) * 1000.0,
            )
            if assessment is not None:
                result.semantic_assessments.append(assessment)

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
