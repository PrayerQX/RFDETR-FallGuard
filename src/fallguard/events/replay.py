"""Replay validated detector caches through the online tracking and event pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from fallguard.config import AppConfig
from fallguard.factory import build_pipeline
from fallguard.schemas import Detection, FallEvent, FrameMetadata
from fallguard.session import make_session_id
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.video import VideoReader


def cached_detections(row: dict[str, Any], metadata: FrameMetadata) -> list[Detection]:
    """Check cache scope and metadata before rebinding to this replay session."""
    if row.get("frame_id") != metadata.frame_id or not isinstance(row.get("detections"), list):
        raise ValueError("cache must contain exactly one sequential row per decoded frame")
    result = []
    for raw in row["detections"]:
        detection = Detection.model_validate(raw)
        if (
            detection.frame_id != metadata.frame_id
            or detection.source_id != metadata.source_id
            or detection.frame_width != metadata.frame_width
            or detection.frame_height != metadata.frame_height
            or not math.isclose(
                detection.timestamp_seconds, metadata.timestamp_seconds, abs_tol=1e-5
            )
        ):
            raise ValueError("cached detection does not match decoded video metadata")
        result.append(detection.model_copy(update=metadata.model_dump()))
    return result


def replay_cached_video(
    config: AppConfig,
    video: Path,
    video_id: str,
    cache: Path,
    output_dir: Path,
    *,
    expected_frames: int,
) -> tuple[list[FallEvent], int]:
    if config.semantic.provider != "none":
        raise ValueError("cache extraction requires semantic.provider=none")
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=output_dir)
    tracker = ByteTrackAdapter(config.tracking)
    frames = 0
    try:
        with (
            cache.open(encoding="utf-8") as stream,
            VideoReader(
                video, source_id=video_id, session_id=make_session_id("candidate-replay")
            ) as reader,
        ):
            for packet in reader.frames():
                line = stream.readline()
                if not line.strip():
                    raise ValueError(f"cache ends before video frame {packet.metadata.frame_id}")
                detections = cached_detections(json.loads(line), packet.metadata)
                tracked = tracker.update(detections, packet.metadata)
                pipeline.process_tracked(packet.image_bgr, packet.metadata, tracked)
                frames += 1
            if stream.read().strip():
                raise ValueError("cache has extra rows beyond the decoded video")
        if frames != expected_frames:
            raise ValueError(
                f"decoded frame count {frames} differs from manifest {expected_frames}"
            )
        pipeline.finish()
        return pipeline.event_manager.all_events(), frames
    finally:
        pipeline.close()


def candidate_from_event(event: FallEvent, record: dict[str, Any], index: int) -> dict[str, Any]:
    """Keep weak labels in the audit bundle, outside the semantic request context."""
    return {
        "candidate_id": f"{record['video_id']}#event-{index}",
        "video_id": record["video_id"],
        "subject_id": record["subject_id"],
        "clip_label": record["label"],
        "expected_semantic_decision_weak": "fall" if record["label"] == "fall" else "not_fall",
        "label_provenance": "clip_level_weak_not_event_confirmed",
        "human_review_status": "pending",
        "event_start_seconds": event.start_time,
        "track_id": event.track_id,
        "keyframe_person_binding": "source_session_track",
        "identity_limit": "ByteTrack association; occlusion and ID switches still require review",
        "event": event.model_dump(mode="json"),
        "images": {item.role.value: item.model_dump(mode="json") for item in event.keyframes},
    }
