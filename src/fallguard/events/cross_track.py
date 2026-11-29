"""Conservative spatial evidence for a tracker identity switch at event onset."""

from __future__ import annotations

from fallguard.schemas import Track


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    left = max(a[0], b[0])
    top = max(a[1], b[1])
    right = min(a[2], b[2])
    bottom = min(a[3], b[3])
    overlap = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


def identity_switch_at_onset(previous: Track, current: Track, onset_time: float) -> bool:
    """Require two near-identical same-frame boxes near onset on distinct track IDs."""
    if (previous.source_id, previous.session_id) != (
        current.source_id,
        current.session_id,
    ) or previous.track_id == current.track_id:
        return False
    earlier = {
        item.frame_id: item
        for item in previous.observations
        if abs(item.timestamp_seconds - onset_time) <= 0.25
    }
    matches = 0
    for item in current.observations:
        other = earlier.get(item.frame_id)
        if (
            other is not None
            and abs(item.timestamp_seconds - onset_time) <= 0.25
            and _iou(other.bbox_xyxy, item.bbox_xyxy) >= 0.95
        ):
            matches += 1
            if matches >= 2:
                return True
    return False
