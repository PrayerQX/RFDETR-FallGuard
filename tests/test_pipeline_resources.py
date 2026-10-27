from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from fallguard.factory import build_pipeline
from fallguard.schemas import FrameMetadata, TrackedDetection


def frame(frame_id=0, **updates):
    return FrameMetadata.model_validate(
        {
            "frame_id": frame_id,
            "timestamp_seconds": float(frame_id),
            "frame_width": 100,
            "frame_height": 100,
            "source_id": "clip",
            "session_id": "run",
            **updates,
        }
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "updates",
    [{"source_id": "other"}, {"session_id": "other"}, {"frame_id": 0}, {"timestamp_seconds": 0}],
)
def test_pipeline_rejects_mixed_or_repeated_frames(development_config, tmp_path, updates):
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    pipeline.process_tracked(image, frame(), [])
    with pytest.raises(ValueError):
        pipeline.process_tracked(image, frame(**{"frame_id": 1, **updates}), [])
    pipeline.close()


@pytest.mark.unit
def test_mismatched_observations_do_not_consume_frame(development_config, tmp_path):
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    observation = TrackedDetection(
        **frame(source_id="other").model_dump(),
        track_id=1,
        bbox_xyxy=(10, 10, 90, 90),
        class_id=0,
        class_name="standing",
        confidence=0.9,
    )
    with pytest.raises(ValueError, match="metadata"):
        pipeline.process_tracked(image, frame(), [observation])
    pipeline.process_tracked(image, frame(), [])
    pipeline.close()


@pytest.mark.unit
@pytest.mark.parametrize("detector_failure", [False, True])
def test_close_releases_all_resources_once_even_after_detector_failure(
    development_config, tmp_path, monkeypatch, detector_failure
):
    pipeline = build_pipeline(
        development_config, with_real_frontend=False, keyframe_output_dir=tmp_path
    )
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    pipeline.process_tracked(image, frame(), [])
    closed = []

    def close_detector():
        closed.append("detector")
        if detector_failure:
            raise RuntimeError("close error")

    pipeline.detector = SimpleNamespace(close=close_detector)
    monkeypatch.setattr(
        pipeline.semantic_router.providers["mock"], "close", lambda: closed.append("provider")
    )
    if detector_failure:
        with pytest.raises(RuntimeError, match="close error"):
            pipeline.close()
    else:
        pipeline.close()
    pipeline.close()
    assert closed == ["detector", "provider"]
    assert not pipeline.frame_buffer._frames
    assert not pipeline.finish().alerts
    with pytest.raises(RuntimeError, match="finished"):
        pipeline.process_tracked(image, frame(1), [])
