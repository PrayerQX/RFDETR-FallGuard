"""Optional second semantic opinion using two surrounding full-scene thumbnails."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2

from fallguard.alert import AlertManager
from fallguard.events.keyframes import BoundedFrameBuffer, BufferedFrame
from fallguard.exceptions import FallGuardError
from fallguard.schemas import (
    AlertDecision,
    FallEvent,
    ImageRef,
    MotionState,
    SemanticAssessment,
    SemanticReviewRequest,
)
from fallguard.semantic.router import SemanticReviewRouter
from fallguard.video import write_image

TASK = (
    "Assess whether the person undergoes an accidental fall across five "
    "chronological images. First and last show the scene; middle images "
    "are closer views. Look for evidence of an abrupt uncontrolled change, "
    "loss of balance or dropped objects, and also for continued self-support "
    "or repeated deliberate exercise. Do not assume a person is resting "
    "or fell based only on the final posture. Return uncertain when the "
    "evidence does not distinguish these possibilities."
)
INCOMPLETE_TASK = (
    "Assess whether the person undergoes an accidental fall across four "
    "chronological images. First and last show the scene; two middle images "
    "are closer views. Look for evidence of an abrupt uncontrolled change, "
    "loss of balance or dropped objects, and also for continued self-support "
    "or deliberate exercise. Do not assume a person is resting or fell "
    "based only on the final posture. Return uncertain when the evidence "
    "does not distinguish these possibilities."
)


@dataclass
class PendingConfirmation:
    event: FallEvent
    original_alert: AlertDecision | None
    state: MotionState
    before: ImageRef
    before_timestamp: float
    last_view_timestamp: float
    last_view_frame: int


class FiveViewConfirmation:
    """Delay positive complete-view alerts until scene context can be reviewed."""

    def __init__(
        self, output_dir: Path, *, allow_incomplete: bool = False, after_seconds: float = 1.5
    ) -> None:
        if not math.isfinite(after_seconds) or after_seconds <= 0:
            raise ValueError("A scene confirmation requires a positive future interval")
        self.after_seconds = after_seconds
        self.output_dir = output_dir
        self.allow_incomplete = allow_incomplete
        self.pending: list[PendingConfirmation] = []

    def schedule(
        self,
        event: FallEvent,
        alert: AlertDecision | None,
        buffer: BoundedFrameBuffer,
        *,
        state: MotionState | None = None,
    ) -> bool:
        if alert is not None:
            state = alert.temporal_state
        elif state is None:
            raise ValueError("Joint review requires a temporal state")
        views = [f for f in event.keyframes if f.person_crop or f.full_frame]
        views.sort(key=lambda f: f.timestamp_seconds)
        roles = {f.role.value for f in views}
        if not (
            (len(views) == 3 and roles == {"before", "during", "after"})
            or (alert is not None and self.allow_incomplete and len(views) == 2 and len(roles) == 2)
        ):
            return False
        if any(
            a.frame_id >= b.frame_id or a.timestamp_seconds >= b.timestamp_seconds
            for a, b in pairwise(views)
        ):
            return False
        first, last = views[0], views[-1]
        candidates = [
            f
            for f in buffer._frames
            if f.metadata.source_id == event.source_id
            and f.metadata.session_id == event.session_id
            and f.metadata.frame_id < first.frame_id
        ]
        if not candidates:
            return False
        target = max(0.0, first.timestamp_seconds - 1.5)
        before = min(candidates, key=lambda f: abs(f.metadata.timestamp_seconds - target))
        # Do not pretend a later buffer fragment is the requested historical context.
        if abs(before.metadata.timestamp_seconds - target) > 0.1:
            return False
        ref = self._scene_ref(event, before, "before")
        self.pending.append(
            PendingConfirmation(
                event,
                alert,
                state,
                ref,
                before.metadata.timestamp_seconds,
                last.timestamp_seconds,
                last.frame_id,
            )
        )
        event.metadata["five_view_status"] = "pending"
        event.metadata["context_view_count"] = len(views) + 2
        return True

    def ready(
        self,
        buffer: BoundedFrameBuffer,
        now: float,
        router: SemanticReviewRouter,
        alert_manager: AlertManager,
        *,
        force: bool = False,
    ) -> list[tuple[FallEvent, AlertDecision | None, SemanticAssessment | None]]:
        completed: list[tuple[FallEvent, AlertDecision | None, SemanticAssessment | None]] = []
        for pending in list(self.pending):
            target = pending.last_view_timestamp + self.after_seconds
            if now < target and not force:
                continue
            event = pending.event
            candidates = [
                f
                for f in buffer._frames
                if f.metadata.source_id == event.source_id
                and f.metadata.session_id == event.session_id
                and f.metadata.frame_id > pending.last_view_frame
            ]
            self.pending.remove(pending)
            if not candidates:
                event.metadata["five_view_status"] = "fallback_no_after_context"
                if pending.original_alert is not None:
                    pending.original_alert.reasons.append(
                        "five-view context unavailable; original alert retained"
                    )
                completed.append((event, pending.original_alert, None))
                continue
            after = min(candidates, key=lambda f: abs(f.metadata.timestamp_seconds - target))
            after_ref = self._scene_ref(event, after, "after")
            views = sorted(
                (f for f in event.keyframes if f.person_crop or f.full_frame),
                key=lambda f: f.timestamp_seconds,
            )
            refs = [pending.before]
            for view in views:
                ref = view.person_crop or view.full_frame
                assert ref is not None
                refs.append(ref)
            refs.append(after_ref)
            timestamps = (
                [pending.before_timestamp]
                + [f.timestamp_seconds for f in views]
                + [after.metadata.timestamp_seconds]
            )
            context = json.dumps(
                {
                    "task": INCOMPLETE_TASK if len(views) == 2 else TASK,
                    "image_timestamps_seconds": timestamps,
                    "semantic_output_language": "English",
                }
            )
            event.metadata.update(
                {
                    "five_view_before_path": str(pending.before.path),
                    "five_view_before_sha256": pending.before.sha256,
                    "five_view_after_path": str(after_ref.path),
                    "five_view_after_sha256": after_ref.sha256,
                }
            )
            try:
                request = SemanticReviewRequest(
                    event=event,
                    text_context=context,
                    image_refs=refs,
                    require_all_images=True,
                )
                assessment = router.review(request)
                decision_manager = alert_manager
                if len(views) == 2:
                    decision_manager = AlertManager(
                        alert_manager.config.model_copy(
                            update={"require_complete_views_for_alert": False}
                        )
                    )
                alert = decision_manager.decide(event, pending.state, assessment)
                alert.reasons.append(f"{len(views) + 2}-view context confirmation completed")
                event.metadata["five_view_status"] = "verified"
                completed.append((event, alert, assessment))
            except FallGuardError as exc:
                event.metadata["five_view_status"] = "fallback_provider_error"
                fallback = pending.original_alert
                if fallback is None:
                    fallback = AlertDecision(
                        event_id=event.event_id,
                        should_alert=False,
                        temporal_state=pending.state,
                        reasons=[
                            f"joint review failed; manual review needed: {type(exc).__name__}"
                        ],
                    )
                else:
                    fallback.reasons.append(
                        "five-view confirmation failed; original alert retained: "
                        f"{type(exc).__name__}"
                    )
                completed.append((event, fallback, None))
        return completed

    def _scene_ref(self, event: FallEvent, frame: BufferedFrame, role: str) -> ImageRef:
        image = frame.image_bgr
        height, width = image.shape[:2]
        scale = min(1.0, 320 / max(height, width))
        if scale < 1:
            image = cv2.resize(
                image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA
            )
        path = (
            self.output_dir / event.event_id / f"five-context-{role}-{frame.metadata.frame_id}.jpg"
        )
        digest = write_image(path, image)
        return ImageRef(
            path=path, sha256=digest, width=image.shape[1], height=image.shape[0], kind="full_frame"
        )
