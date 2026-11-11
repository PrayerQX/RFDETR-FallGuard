"""Optional, bounded motion rechecks for a still-active tracked event."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2

from fallguard.config import EventConfig, PrivacyConfig
from fallguard.events.keyframes import BoundedFrameBuffer, BufferedFrame, TrackKey
from fallguard.schemas import EventStatus, FallEvent, ImageRef, KeyframeRole, KeyframeSelection
from fallguard.video import write_image


@dataclass(frozen=True)
class Pending:
    timestamp: float
    frame_id: int
    parent_event_id: str


class MotionRecheck:
    """Trigger from observed motion only; never consult offline annotation labels."""

    def __init__(self, config: EventConfig, privacy: PrivacyConfig, output_dir: Path) -> None:
        if not privacy.retain_person_crops:
            raise ValueError("motion rechecks require retained person crops")
        self.config = config
        self.output_dir = output_dir
        self._pending: dict[TrackKey, Pending] = {}
        self._last_trigger: dict[TrackKey, float] = {}
        self._last_seen: dict[TrackKey, float] = {}
        self._previous_above: dict[TrackKey, bool] = {}
        self.events: list[FallEvent] = []

    def update(
        self, buffer: BoundedFrameBuffer, frame: BufferedFrame, active_events: list[FallEvent]
    ) -> list[FallEvent]:
        now = frame.metadata.timestamp_seconds
        active = {(e.source_id, e.session_id, e.track_id): e for e in active_events}
        for key, score in frame.motion_scores.items():
            self._last_seen[key] = now
            above = math.isfinite(score) and score >= self.config.motion_recheck_threshold
            if (
                above
                and not self._previous_above.get(key, False)
                and key not in self._pending
                and key in active
                and now - self._last_trigger.get(key, -1e9)
                >= self.config.motion_recheck_cooldown_seconds
            ):
                self._pending[key] = Pending(now, frame.metadata.frame_id, active[key].event_id)
                self._last_trigger[key] = now
            self._previous_above[key] = above
        completed = []
        for key, pending in list(self._pending.items()):
            if now < pending.timestamp + 1.0:
                continue
            event = self._make_event(buffer, key, pending)
            if event is not None:
                self.events.append(event)
                completed.append(event)
            del self._pending[key]
        for key, seen in list(self._last_seen.items()):
            if key not in self._pending and now - seen > 30.0:
                self._last_seen.pop(key, None)
                self._last_trigger.pop(key, None)
                self._previous_above.pop(key, None)
        return completed

    def _make_event(
        self, buffer: BoundedFrameBuffer, key: TrackKey, pending: Pending
    ) -> FallEvent | None:
        available = [f for f in buffer._frames if key in f.person_bboxes]
        before = [f for f in available if f.metadata.timestamp_seconds < pending.timestamp]
        during = [
            f
            for f in available
            if pending.timestamp <= f.metadata.timestamp_seconds <= pending.timestamp + 0.5
        ]
        after = [f for f in available if f.metadata.timestamp_seconds >= pending.timestamp + 0.75]
        if not (before and during and after):
            return None
        chosen = {
            KeyframeRole.BEFORE: min(
                before, key=lambda f: abs(f.metadata.timestamp_seconds - (pending.timestamp - 0.5))
            ),
            KeyframeRole.DURING: max(during, key=lambda f: f.motion_scores.get(key, 0.0)),
            KeyframeRole.AFTER: min(
                after, key=lambda f: abs(f.metadata.timestamp_seconds - (pending.timestamp + 1.0))
            ),
        }
        if len({f.metadata.frame_id for f in chosen.values()}) != 3:
            return None
        event = FallEvent(
            source_id=key[0],
            session_id=key[1],
            track_id=key[2],
            start_frame=pending.frame_id,
            start_time=pending.timestamp,
            end_frame=chosen[KeyframeRole.AFTER].metadata.frame_id,
            end_time=chosen[KeyframeRole.AFTER].metadata.timestamp_seconds,
            status=EventStatus.WINDOW_CLOSED,
            metadata={
                "candidate_kind": "motion_recheck",
                "parent_event_id": pending.parent_event_id,
            },
            transition_reasons=["new motion observed during active event"],
        )
        for role, frame in chosen.items():
            x1, y1, x2, y2 = (round(v) for v in frame.person_bboxes[key])
            h, w = frame.image_bgr.shape[:2]
            x1, x2, y1, y2 = max(0, x1), min(w, x2), max(0, y1), min(h, y2)
            pad_x, pad_y = (x2 - x1) // 2, (y2 - y1) // 2
            x1, x2, y1, y2 = (
                max(0, x1 - pad_x),
                min(w, x2 + pad_x),
                max(0, y1 - pad_y),
                min(h, y2 + pad_y),
            )
            crop = frame.image_bgr[y1:y2, x1:x2]
            if not crop.size:
                return None
            ratio = min(1.0, 640 / max(crop.shape[:2]))
            if ratio < 1:
                crop = cv2.resize(
                    crop,
                    (round(crop.shape[1] * ratio), round(crop.shape[0] * ratio)),
                    interpolation=cv2.INTER_AREA,
                )
            path = (
                self.output_dir
                / event.event_id
                / f"{role.value}-frame-{frame.metadata.frame_id}-context.jpg"
            )
            digest = write_image(path, crop)
            image = ImageRef(
                path=path,
                sha256=digest,
                width=crop.shape[1],
                height=crop.shape[0],
                kind="person_crop",
            )
            event.keyframes.append(
                KeyframeSelection(
                    frame_id=frame.metadata.frame_id,
                    timestamp_seconds=frame.metadata.timestamp_seconds,
                    role=role,
                    reason="motion-triggered contextual person view",
                    person_crop=image,
                    score=frame.motion_scores.get(key, 0.0),
                )
            )
        return event
