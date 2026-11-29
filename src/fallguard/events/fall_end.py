"""Conservative, explicitly experimental motion-stability endpoint estimate."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

from fallguard.config import EventConfig
from fallguard.schemas import FallEvent, TrackedDetection


@dataclass
class _Window:
    observations: deque[tuple[int, float, float, float]] = field(default_factory=deque)
    min_center_y: float | None = None
    saw_downward_motion: bool = False
    last_timestamp: float | None = None


class FallEndEstimator:
    """Estimate stable onset from consecutive same-track low-posture observations.

    This is not a ground-truth boundary. Detector jitter, voluntary movements, camera
    motion and identity switches can all invalidate it. No label data is consulted.
    """

    def __init__(self, config: EventConfig, low_postures: set[str]) -> None:
        self.config = config
        self.low_postures = {p.lower() for p in low_postures}
        self._windows: dict[str, _Window] = {}

    def update(
        self, events: list[FallEvent], observations: list[TrackedDetection]
    ) -> list[FallEvent]:
        by_track = {(x.source_id, x.session_id, x.track_id): x for x in observations}
        updated: list[FallEvent] = []
        live_ids = {e.event_id for e in events}
        for event_id in list(self._windows):
            if event_id not in live_ids:
                del self._windows[event_id]
        for event in events:
            if event.metadata.get("fall_end_estimate_status") == "estimated":
                continue
            key = (event.source_id, event.session_id, event.track_id)
            obs = by_track.get(key)
            if obs is None or obs.class_name.lower() not in self.low_postures:
                self._windows.pop(event.event_id, None)
                continue
            state = self._windows.setdefault(event.event_id, _Window())
            window = state.observations
            timestamp = obs.timestamp_seconds
            if (
                state.last_timestamp is not None
                and timestamp - state.last_timestamp
                > self.config.fall_end_max_observation_gap_seconds + 1e-9
            ):
                window.clear()
                state.min_center_y = None
                state.saw_downward_motion = False
            state.last_timestamp = timestamp
            cx, cy = obs.center
            normalized_y = cy / obs.frame_height
            state.min_center_y = (
                min(state.min_center_y, normalized_y)
                if state.min_center_y is not None
                else normalized_y
            )
            if normalized_y - state.min_center_y >= self.config.fall_end_min_downward_displacement:
                state.saw_downward_motion = True
            if obs.frame_id <= event.start_frame:
                continue
            window.append((obs.frame_id, timestamp, cx / obs.frame_width, cy / obs.frame_height))
            span = self.config.fall_end_max_center_span
            while window and (
                max(x[2] for x in window) - min(x[2] for x in window) > span
                or max(x[3] for x in window) - min(x[3] for x in window) > span
            ):
                window.popleft()
            if (
                len(window) >= 3
                and state.saw_downward_motion
                and window[0][0] > event.start_frame
                and timestamp - window[0][1] + 1e-9 >= self.config.fall_end_stable_seconds
            ):
                stable_start = window[0]
                chosen = stable_start
                if self.config.fall_end_estimate_position == "stable_midpoint":
                    chosen = window[len(window) // 2]
                event.metadata.pop("fall_end_estimate_reason", None)
                event.metadata.update(
                    {
                        "fall_end_estimate_status": "estimated",
                        "fall_end_frame_exclusive_estimate": chosen[0],
                        "fall_end_estimate_timestamp_seconds": chosen[1],
                        "fall_end_stable_start_frame": stable_start[0],
                        "fall_end_confirmed_at_frame": obs.frame_id,
                        "fall_end_estimate_method": (
                            "low_posture_stable_bbox_center_"
                            f"{self.config.fall_end_estimate_position}_experimental"
                        ),
                    }
                )
                self._windows.pop(event.event_id, None)
                updated.append(event)
        return updated

    @staticmethod
    def mark_unavailable(event: FallEvent) -> None:
        if event.metadata.get("fall_end_estimate_status") != "estimated":
            event.metadata["fall_end_estimate_status"] = "unavailable"
            event.metadata["fall_end_estimate_reason"] = (
                "insufficient_continuous_stable_observations"
            )
