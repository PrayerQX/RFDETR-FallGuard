"""Bounded multi-source monitoring. Models are shared, tracker and decision state are not."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import math
import os
import re
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from app.camera_review import CameraProfile, CameraProvider, camera_profile
from app.workbench_worker import local_config
from fallguard.detection.base import Detector
from fallguard.pipeline import FallGuardPipeline, PipelineResult
from fallguard.schemas import (
    AlertDecision,
    Detection,
    FallEvent,
    FrameMetadata,
    SemanticAssessment,
    SemanticReviewRequest,
    TrackedDetection,
)
from fallguard.semantic.providers.local_qwen import LocalQwenProvider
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


def context_frames(meta: Json) -> list[int]:
    """Expose verified scene frame numbers, never paths or image bytes."""
    if meta.get("five_view_status") != "verified":
        return []
    result = []
    for side in ("before", "after"):
        name = str(meta.get(f"five_view_{side}_path") or "")
        match = re.search(rf"(?:^|[/\\])five-context-{side}-(\d{{1,12}})\.jpe?g$", name)
        if match is None:
            return []
        result.append(int(match[1]))
    return result if result[0] < result[1] else []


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
        "contextFrames": context_frames(event.metadata),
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


class GuardedDetector:
    """Serialize access to the detector without waiting on another room's text generation."""

    component_kind = "real"

    def __init__(self, model: Detector) -> None:
        self.model = model
        self.lock = threading.Lock()

    def load(self) -> None:
        with self.lock:
            self.model.load()

    def predict_frame(self, image: Any, metadata: FrameMetadata) -> list[Detection]:
        with self.lock:
            return self.model.predict_frame(image, metadata)

    def close(self) -> None:
        with self.lock:
            self.model.close()


class GuardedRouter(SemanticReviewRouter):
    def __init__(self, router: SemanticReviewRouter) -> None:
        super().__init__(router.config, router.providers)
        self.lock = threading.Lock()

    def warm_camera(self, *, compact: bool = False) -> None:
        # A camera should not have to wait for a cold model at its first fall candidate.
        with self.lock:
            provider = self.providers.get("local_qwen")
            if provider is not None:
                preload = getattr(provider, "load", None)
                if preload is not None:
                    preload()
                if compact and isinstance(provider, LocalQwenProvider):
                    provider.warm_camera()

    def camera_router(self, profile: CameraProfile) -> GuardedRouter:
        if not profile.compact:
            return self
        provider = self.providers.get("local_qwen")
        if not isinstance(provider, LocalQwenProvider):
            return self
        camera = GuardedRouter(self)
        camera.providers = {**self.providers, "local_qwen": CameraProvider(provider)}
        # File and camera requests still share one underlying GPU model and one lock.
        camera.lock = self.lock
        return camera

    def review(self, request: SemanticReviewRequest) -> SemanticAssessment:
        with self.lock:
            return super().review(request)


def shared_area(a: list[float], b: list[float]) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / area if area > 0 else 0.0


def flag_overlaps(
    records: list[Json], overlaps: dict[tuple[int, int], list[tuple[int, float]]]
) -> None:
    """Flag for human review only. Never alter either event's original decision."""
    positive = sorted((r for r in records if r["alert"]), key=lambda r: r["decidedAt"])
    for earlier, later in combinations(positive, 2):
        a, b = sorted([earlier["track"], later["track"]])
        if a == b or "possibleDuplicateOf" in later:
            continue
        for frame, overlap in reversed(overlaps.get((a, b), [])):
            if frame < max(earlier["startFrame"], later["startFrame"]):
                break
            if all(r["endFrame"] is None or frame <= r["endFrame"] for r in (earlier, later)):
                later.update(
                    {
                        "possibleDuplicateOf": earlier["id"],
                        "overlapFrame": frame,
                        "overlapIou": overlap,
                    }
                )
                break


@dataclass
class Observation:
    metadata: FrameMetadata
    jpeg: bytes
    tracks: list[TrackedDetection]


class OrderedReview:
    """Bounded camera handoff. The worker alone owns temporal and semantic state.

    Throttle admission at the memory limit, never reorder or discard accepted frames.
    The decoder can continue replacing its latest input independently.
    """

    def __init__(self, consume: Callable[[Observation], list[Json]]) -> None:
        self.consume = consume
        self.jobs: deque[Observation] = deque()
        self.size = 0
        self.count = 0
        self.through = -1
        self.events: list[Json] = []
        self.condition = threading.Condition()
        self.closed = False
        self.error = False
        self.thread = threading.Thread(target=self._run, daemon=True, name="ordered-review")
        self.thread.start()

    def _run(self) -> None:
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or bool(self.jobs))
                    if not self.jobs:
                        return
                    job = self.jobs.popleft()
                    self.size -= len(job.jpeg)
                    self.condition.notify_all()
                events = self.consume(job)
                with self.condition:
                    self.events = events
                    self.through = job.metadata.frame_id
                    self.count += 1
                    self.condition.notify_all()
        except Exception:
            with self.condition:
                self.error = True
                self.closed = True
                self.condition.notify_all()

    def submit(self, job: Observation) -> None:
        with self.condition:
            self.condition.wait_for(
                lambda: (
                    self.closed
                    or (len(self.jobs) < 180 and self.size + len(job.jpeg) <= 16 * 1024 * 1024)
                )
            )
            if self.closed:
                raise RuntimeError("Camera review stopped")
            self.jobs.append(job)
            self.size += len(job.jpeg)
            self.condition.notify_all()

    def snapshot(self) -> tuple[list[Json], int, int]:
        with self.condition:
            if self.error:
                raise RuntimeError("Camera review failed")
            return self.events, self.through, self.count

    def close(self, flush: bool) -> None:
        with self.condition:
            self.closed = True
            if not flush:
                self.jobs.clear()
                self.size = 0
            self.condition.notify_all()
        self.thread.join()
        if flush and self.error:
            raise RuntimeError("Camera review failed")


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
    serial: threading.Lock = field(default_factory=threading.Lock)
    overlaps: dict[tuple[int, int], list[tuple[int, float]]] = field(default_factory=dict)
    hints: dict[str, Json] = field(default_factory=dict)

    review: OrderedReview | None = None

    def __post_init__(self) -> None:
        if self.source in {"camera", "rtsp"}:
            self.review = OrderedReview(self._consume)

    def _consume(self, job: Observation) -> list[Json]:
        import cv2
        import numpy as np

        bgr = cv2.imdecode(
            np.frombuffer(job.jpeg, dtype=np.uint8),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION,
        )
        if bgr is None or not bgr.size:
            raise ValueError("Undecodable camera review frame")
        result = self.pipeline.process_tracked(bgr, job.metadata, job.tracks)
        return self.reviewed_events(result, job.metadata.frame_id)

    def reviewed_events(self, result: PipelineResult, number: int) -> list[Json]:
        for decision in result.alerts:
            self.alerts[decision.event_id] = decision
        # A complete per-source history belongs to this session only. Keep response size bounded.
        records = self.pipeline.all_events()
        window = {e.event_id: e for e in records[-64:]}
        if self.alerts:
            for e in records:
                if e.event_id not in self.alerts or any(
                    a.event_id == e.event_id for a in result.alerts
                ):
                    window[e.event_id] = e
        for left, right in combinations(result.tracked_detections, 2):
            score = shared_area(list(left.bbox_xyxy), list(right.bbox_xyxy))
            if score >= 0.95 and left.track_id != right.track_id:
                a, b = sorted([left.track_id, right.track_id])
                rows = self.overlaps.setdefault((a, b), [])
                rows.append((number, score))
                del rows[:-360]
        if number % 120 == 0:
            self.overlaps = {
                key: history
                for key, history in self.overlaps.items()
                if history[-1][0] >= number - 1200
            }
        events = [describe(e, self.alerts.get(e.event_id)) for e in window.values()]
        flag_overlaps(events, self.overlaps)
        for event in events:
            if "possibleDuplicateOf" in event:
                self.hints[event["id"]] = {
                    k: event[k] for k in ("possibleDuplicateOf", "overlapIou", "overlapFrame")
                }
            event.update(self.hints.get(event["id"], {}))
        return events

    def collect(self, result: PipelineResult, final: bool = False) -> Json:
        if self.review is not None and not final:
            events, through, count = self.review.snapshot()
        else:
            events = self.reviewed_events(result, self.frame)
            through, count = self.frame, self.processed
        return {
            "sessionId": self.session,
            "source": self.source,
            "frameId": max(self.frame, 0),
            "sourceTime": max(self.timestamp, 0),
            "width": self.width,
            "height": self.height,
            "processed": self.processed,
            "reviewedThrough": through,
            "reviewQueue": self.processed - count,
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
            "events": events,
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
        if self.review is not None:
            detector = self.pipeline.detector
            tracker = self.pipeline.tracker
            if detector is None or tracker is None:
                raise RuntimeError("Missing camera frontend")
            detections = detector.predict_frame(bgr, metadata)
            tracked = tracker.update(detections, metadata)
            self.review.submit(Observation(metadata, jpeg, tracked))
            result = PipelineResult(detections=detections, tracked_detections=tracked)
        else:
            result = self.pipeline.process_frame(bgr, metadata)
        self.frame = number
        self.timestamp = at
        self.width = w
        self.height = h
        self.processed += 1
        self.last_seen = time.monotonic()
        return self.collect(result)


class LiveHub:
    """A separate lock for each stream and each shared model."""

    def __init__(self, workspace: Any) -> None:
        self.workspace = workspace
        self.io = threading.Lock()
        self.channels: dict[str, Channel] = {}
        self.detector: Any = None
        self.router: GuardedRouter | None = None
        self.profile = camera_profile()

    def start(self, source: str, *, network: bool = False) -> Json:
        if (network and source != "rtsp") or (not network and source not in ("camera", "file")):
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

        if self.detector is None:
            torch.set_num_threads(3)
        uid = uuid.uuid4().hex
        config = local_config("small")
        live = source in {"camera", "rtsp"}
        if live:
            self.profile.configure(config)
        config.runtime.source_id = uid
        self.workspace.root.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=self.workspace.root.resolve(), prefix="monitor-")
        try:
            pipe = build_pipeline(
                config,
                with_real_frontend=True,
                keyframe_output_dir=Path(temp.name),
                cloud_image_consent=False,
                scene_after_seconds=self.profile.scene_after_s if live else 1.5,
                joint_complete_views=live and self.profile.compact,
            )
            if self.detector is None:
                if pipe.detector is None:
                    raise RuntimeError("Detector unavailable")
                pipe.detector.load()
                self.detector = GuardedDetector(pipe.detector)
                self.router = GuardedRouter(pipe.semantic_router)
            if self.router is None:
                raise RuntimeError("Missing shared local model")
            pipe.detector = self.detector
            pipe.semantic_router = self.router
            if live:
                self.router.warm_camera(compact=self.profile.compact)
                pipe.semantic_router = self.router.camera_router(self.profile)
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

    def frame(self, uid: str, frame: int, at: float, jpeg: bytes, *, network: bool = False) -> Json:
        with self.io:
            channel = self._get(uid)
        with channel.serial:
            with self.io:
                self._get(uid)
            if (channel.source == "rtsp") != network:
                raise HTTPException(409, "Mismatched input type")
            try:
                return channel.accept(frame, at, jpeg)
            except HTTPException:
                raise
            except Exception as exc:
                with self.io:
                    self._drop(uid)
                raise HTTPException(500, "Frame analysis failed. Reconnect this point.") from exc

    def finish(self, uid: str, *, network: bool = False) -> Json:
        with self.io:
            channel = self._get(uid)
        with channel.serial:
            with self.io:
                self._get(uid)
            if (channel.source == "rtsp") != network:
                raise HTTPException(409, "Mismatched input type")
            try:
                if channel.review is not None:
                    channel.review.close(flush=True)
                return channel.collect(channel.pipeline.finish(), final=True)
            finally:
                with self.io:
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
            if channel.review is not None:
                channel.review.close(flush=False)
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
                if c.source == "rtsp" and not shutdown:
                    continue  # CameraManager owns its viewer lease independently of frame traffic.
                if (shutdown or time.monotonic() - c.last_seen > LEASE) and c.serial.acquire(
                    blocking=False
                ):
                    try:
                        self._drop(uid)
                    finally:
                        c.serial.release()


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

    def close_browser(uid: str) -> Json:
        return hub.finish(uid)

    app.add_api_route("/api/samples/{case}/{asset}", sample, methods=["GET", "HEAD"])
    app.add_api_route("/api/streams", begin, methods=["POST"])
    app.add_api_route("/api/streams/{uid}", push, methods=["PUT"])
    app.add_api_route("/api/streams/{uid}/keep", hub.refresh, methods=["POST"])
    app.add_api_route("/api/streams/{uid}", close_browser, methods=["DELETE"])
