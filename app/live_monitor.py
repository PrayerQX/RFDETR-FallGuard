"""Bounded multi-source monitoring. Models are shared, tracker and decision state are not."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import math
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from app.workbench_worker import local_config
from fallguard.pipeline import FallGuardPipeline, PipelineResult
from fallguard.schemas import AlertDecision, FallEvent, FrameMetadata
from fallguard.semantic.router import SemanticReviewRouter

ROOT = Path("artifacts/workbench-samples")
LIMIT = 4
MAX_JPEG = 2 * 1024 * 1024
LEASE = 125
Json = dict[str, Any]


def sample_ready() -> bool:
    return all(
        (ROOT / sample / name).is_file()
        for sample in ("fall", "adl")
        for name in ("video.mp4", "poster.jpg", "replay.json")
    )


def describe(event: FallEvent, alert: AlertDecision | None) -> Json:
    value: Json = {
        "id": event.event_id,
        "track": event.track_id,
        "startFrame": event.start_frame,
        "startTime": event.start_time,
        "endFrame": event.end_frame,
        "endTime": event.end_time,
        "parentId": event.metadata.get("parent_event_id"),
        "duplicateOf": None,
        "phase": "pending",
        "alert": False,
        "reason": "",
        "delivered": False,
        "semantic": None,
        "decidedAt": None,
        "confidence": None,
        "keyframes": [
            {"role": f.role.value, "frame": f.frame_id, "time": f.timestamp_seconds}
            for f in event.keyframes
        ],
    }
    if alert is None:
        return value
    semantic = alert.semantic_assessment
    value.update(
        {
            "alert": alert.should_alert,
            "delivered": alert.delivered,
            "decidedAt": alert.decision_time_utc.isoformat(),
            "duplicateOf": alert.suppressed_duplicate_of_event_id,
            "reasons": list(alert.reasons),
        }
    )
    if semantic is not None and semantic.schema_valid and semantic.provider_success:
        decision = semantic.model_dump(mode="json")["decision"]
        value.update(
            {
                "semantic": decision,
                "reason": semantic.reason,
                "confidence": semantic.confidence,
                "phase": "duplicate" if alert.suppressed_duplicate_of_event_id else decision,
            }
        )
    else:
        value.update({"phase": "error", "reason": "Semantic review incomplete"})
    return value


@dataclass
class Channel:
    pipeline: FallGuardPipeline
    temp: tempfile.TemporaryDirectory[str]
    source: str
    session: str
    created: float = field(default_factory=time.monotonic)
    last_seen: float = field(default_factory=time.monotonic)
    frame: int = -1
    timestamp: float = -1.0
    width: int = 0
    height: int = 0
    processed: int = 0
    alerts: dict[str, AlertDecision] = field(default_factory=dict)

    def collect(self, result: PipelineResult, final: bool = False) -> Json:
        for a in result.alerts:
            self.alerts[a.event_id] = a
        # A complete per-source history belongs to this session only. Keep response size bounded.
        records = self.pipeline.all_events()
        window = {e.event_id: e for e in records[-64:]}
        if self.alerts:
            for e in records:
                if e.event_id not in self.alerts or any(
                    a.event_id == e.event_id for a in result.alerts
                ):
                    window[e.event_id] = e
        return {
            "sessionId": self.session,
            "source": self.source,
            "frameId": max(self.frame, 0),
            "sourceTime": max(self.timestamp, 0),
            "width": self.width,
            "height": self.height,
            "processed": self.processed,
            "status": "ended" if final else "running",
            "tracks": [
                {
                    "id": t.track_id,
                    "box": list(t.bbox_xyxy),
                    "label": t.class_name,
                    "score": t.confidence,
                }
                for t in result.tracked_detections
            ],
            "events": [describe(e, self.alerts.get(e.event_id)) for e in window.values()],
        }

    def accept(self, number: int, at: float, jpeg: bytes) -> Json:
        from io import BytesIO

        import cv2
        import numpy as np
        from PIL import Image

        if (
            not math.isfinite(at)
            or at < 0
            or number <= self.frame
            or at <= self.timestamp
            or number > 2**40
        ):
            raise HTTPException(409, "Frame IDs and timestamps must increase")
        if not jpeg.startswith(b"\xff\xd8") or len(jpeg) > MAX_JPEG:
            raise HTTPException(400, "Expected one JPEG frame")
        try:
            with Image.open(BytesIO(jpeg)) as header:
                w, h = header.size
                if (
                    header.format != "JPEG"
                    or min(w, h) < 32
                    or max(w, h) > 1280
                    or w * h > 1280 * 720
                ):
                    raise ValueError("Unsupported dimensions")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "Invalid JPEG or frame size") from exc
        bgr = cv2.imdecode(
            np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )
        if bgr is None or bgr.shape[:2] != (h, w):
            raise HTTPException(400, "Undecodable frame")
        if self.processed and (self.width, self.height) != (w, h):
            raise HTTPException(409, "Frame size changed. Reconnect the monitoring point.")
        metadata = FrameMetadata(
            frame_id=number,
            timestamp_seconds=at,
            source_id=self.session,
            session_id=self.session,
            frame_width=w,
            frame_height=h,
        )
        result = self.pipeline.process_frame(bgr, metadata)
        self.frame = number
        self.timestamp = at
        self.width = w
        self.height = h
        self.processed += 1
        self.last_seen = time.monotonic()
        return self.collect(result)


class LiveHub:
    """One fair submission at a time per browser stream. Serialize access to the shared GPU."""

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        self.io = threading.Lock()
        self.channels: dict[str, Channel] = {}
        self.detector: Any = None
        self.router: SemanticReviewRouter | None = None

    def start(self, source: str) -> Json:
        if source not in ("camera", "file"):
            raise HTTPException(400, "Choose a camera or recorded video")
        with self.io:
            with self.workspace.lock:
                if self.workspace.closed or self.workspace.busy():
                    raise HTTPException(409, "Offline analysis already in progress")
                if self.workspace.stream_count >= LIMIT:
                    raise HTTPException(429, "Monitoring point limit reached")
                self.workspace.stream_count += 1
            try:
                return self._create(source)
            except Exception:
                with self.workspace.lock:
                    self.workspace.stream_count -= 1
                if not self.channels:
                    self._unload()
                raise

    def _create(self, source: str) -> Json:
        os.environ.update(
            HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false"
        )
        import torch

        from fallguard.factory import build_pipeline

        torch.set_num_threads(3)
        uid = uuid.uuid4().hex
        config = local_config("small")
        config.runtime.source_id = uid
        self.workspace.root.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=self.workspace.root.resolve(), prefix="monitor-")
        try:
            pipe = build_pipeline(
                config,
                with_real_frontend=True,
                keyframe_output_dir=Path(temp.name),
                cloud_image_consent=False,
            )
            if self.detector is None:
                if pipe.detector is None:
                    raise RuntimeError("Detector unavailable")
                pipe.detector.load()
                self.detector = pipe.detector
                self.router = pipe.semantic_router
            else:
                if self.router is None:
                    raise RuntimeError("Missing shared local model")
                pipe.detector = self.detector
                pipe.semantic_router = self.router
            self.channels[uid] = Channel(pipe, temp, source, uid)
            return {"sessionId": uid, "source": source, "model": "small", "status": "running"}
        except Exception:
            temp.cleanup()
            raise

    def _get(self, uid: str) -> Channel:
        if uid not in self.channels:
            raise HTTPException(404, "Monitoring session has expired")
        return self.channels[uid]

    def refresh(self, uid: str) -> Json:
        with self.io:
            self._get(uid).last_seen = time.monotonic()
            return {"sessionId": uid}

    def frame(self, uid: str, frame: int, at: float, jpeg: bytes) -> Json:
        with self.io:
            channel = self._get(uid)
            try:
                return channel.accept(frame, at, jpeg)
            except HTTPException:
                raise
            except Exception as exc:
                self._drop(uid)
                raise HTTPException(500, "Frame analysis failed. Reconnect this point.") from exc

    def finish(self, uid: str) -> Json:
        with self.io:
            channel = self._get(uid)
            try:
                return channel.collect(channel.pipeline.finish(), final=True)
            finally:
                self._drop(uid)

    def _unload(self) -> None:
        if self.detector is not None:
            self.detector.close()
            self.detector = None
        if self.router is not None:
            self.router.close()
            self.router = None
        gc.collect()
        with contextlib.suppress(ImportError):
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _drop(self, uid: str) -> None:
        channel = self.channels.pop(uid)
        try:
            # The hub owns both model objects; a channel only owns its temporal state.
            pipe = channel.pipeline
            pipe.detector = None
            pipe.semantic_router = SemanticReviewRouter(pipe.semantic_router.config, {})
            pipe.close()
            channel.temp.cleanup()
            if not self.channels:
                self._unload()
        finally:
            with self.workspace.lock:
                self.workspace.stream_count -= 1

    def expire(self, shutdown: bool = False) -> None:
        with self.io:
            for uid, c in list(self.channels.items()):
                if shutdown or time.monotonic() - c.last_seen > LEASE:
                    self._drop(uid)


def install_routes(app: FastAPI, hub: LiveHub, ready: Any) -> None:
    def sample(case: str, asset: str) -> FileResponse:
        names = {"video": "video.mp4", "poster": "poster.jpg", "replay": "replay.json"}
        if case not in ("fall", "adl") or asset not in names or not sample_ready():
            raise HTTPException(404, "Sample unavailable")
        return FileResponse(ROOT / case / names[asset])

    def begin(source: str) -> Json:
        if not ready():
            raise HTTPException(503, "Local detection and semantic models required")
        return hub.start(source)

    async def push(uid: str, frame: int, at: float, request: Request) -> Json:
        size = request.headers.get("content-length", "")
        if (
            request.headers.get("content-type") != "image/jpeg"
            or not size.isdecimal()
            or len(size) > 9
            or not 0 < int(size) <= MAX_JPEG
            or request.headers.get("transfer-encoding")
        ):
            raise HTTPException(400, "Supply a JPEG frame up to 2 MiB")
        data = await request.body()
        return await asyncio.to_thread(hub.frame, uid, frame, at, data)

    app.add_api_route("/api/samples/{case}/{asset}", sample, methods=["GET", "HEAD"])
    app.add_api_route("/api/streams", begin, methods=["POST"])
    app.add_api_route("/api/streams/{uid}", push, methods=["PUT"])
    app.add_api_route("/api/streams/{uid}/keep", hub.refresh, methods=["POST"])
    app.add_api_route("/api/streams/{uid}", hub.finish, methods=["DELETE"])
