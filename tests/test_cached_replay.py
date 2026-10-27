from __future__ import annotations

import json

import numpy as np
import pytest

from fallguard.events.replay import cached_detections, candidate_from_event, replay_cached_video
from fallguard.schemas import Detection, FrameMetadata
from fallguard.semantic.requests import candidate_request
from fallguard.video import FramePacket


def metadata(frame_id=0):
    return FrameMetadata(
        frame_id=frame_id,
        timestamp_seconds=float(frame_id),
        frame_width=100,
        frame_height=100,
        source_id="clip",
        session_id="replay",
    )


def row(frame_id=0):
    item = Detection(
        **metadata(frame_id).model_dump(),
        bbox_xyxy=(10, 10, 80, 90),
        class_id=1,
        class_name="standing" if frame_id == 0 else "lying",
        confidence=0.9,
    )
    return {"frame_id": frame_id, "detections": [item.model_dump(mode="json")]}


@pytest.mark.unit
@pytest.mark.parametrize(
    "field,value",
    [("source_id", "other"), ("frame_width", 101), ("timestamp_seconds", 0.5), ("frame_id", 1)],
)
def test_cache_scope_mismatch_is_rejected(field, value):
    value_row = row()
    value_row["detections"][0][field] = value
    with pytest.raises(ValueError, match="metadata"):
        cached_detections(value_row, metadata())


@pytest.mark.integration
@pytest.mark.parametrize("cache_frames", [2, 3, 4])
def test_cache_replay_binds_person_and_checks_complete_video(
    development_config, tmp_path, monkeypatch, cache_frames
):
    pytest.importorskip("supervision")
    import fallguard.events.replay as module

    class Reader:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def frames(self):
            for index in range(3):
                yield FramePacket(metadata(index), np.zeros((100, 100, 3), dtype=np.uint8))

    monkeypatch.setattr(module, "VideoReader", Reader)
    config = development_config.model_copy(deep=True)
    config.semantic.provider = "none"
    config.temporal.candidate_on_lying_posture = True
    config.temporal.confirm_on_lying_posture = True
    cache = tmp_path / "detections.jsonl"
    cache.write_text("".join(json.dumps(row(index)) + "\n" for index in range(cache_frames)))
    if cache_frames != 3:
        with pytest.raises(ValueError, match="cache"):
            replay_cached_video(
                config, tmp_path / "clip.mp4", "clip", cache, tmp_path, expected_frames=3
            )
        return
    events, frames = replay_cached_video(
        config, tmp_path / "clip.mp4", "clip", cache, tmp_path, expected_frames=3
    )
    assert frames == 3 and len(events) == 1
    candidate = candidate_from_event(
        events[0], {"video_id": "clip", "subject_id": 1, "label": "fall"}, 1
    )
    request = candidate_request(candidate)
    assert candidate["keyframe_person_binding"] == "source_session_track"
    assert request.event.track_id == events[0].track_id
    assert [item.role.value for item in request.event.keyframes] == ["before", "during", "after"]
