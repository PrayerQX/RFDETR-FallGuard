"""Operator-configured RTSP cameras for a single-user, loopback-only monitoring station.

The browser never submits camera addresses or passwords. Each stream has a decoder that
replaces the latest sampled JPEG and a detector that takes the newest available frame.
Inference continues independently of the selected room while the viewer lease is active.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

from app.live_monitor import LEASE, LIMIT, LiveHub

Json = dict[str, Any]
TARGET_HZ = 10
FINAL_SECONDS = 30.0
MAX_CACHE = 16 * 1024 * 1024


@dataclass(frozen=True)
class Endpoint:
    key: str
    label: str
    url: str = field(repr=False)


def catalog(path: Path) -> dict[str, Endpoint]:
    import json

    if not path.is_file():
        return {}
    if path.stat().st_size > 65536:
        raise ValueError("Camera configuration too large")
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or len(rows) > 128:
        raise ValueError("Invalid camera list")
    items: dict[str, Endpoint] = {}
    used = set()
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "label", "url"}:
            raise ValueError("Invalid camera fields")
        key, label, url = row["id"], row["label"], row["url"]
        if (
            not isinstance(key, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", key)
            or key in items
            or not isinstance(label, str)
            or not label.strip()
            or len(label) > 64
            or not label.isprintable()
            or "://" in label
            or "@" in label
            or not isinstance(url, str)
            or len(url) > 2048
            or not url.isprintable()
            or any(ch.isspace() for ch in url)
            or url in used
        ):
            raise ValueError("Invalid camera entry")
        uri = urlsplit(url)
        if (
            uri.scheme != "rtsp"
            or not uri.hostname
            or uri.fragment
            or uri.port == 0
            or "\\" in url
            or not url.startswith("rtsp://")
        ):
            raise ValueError("Expected RTSP endpoint")
        items[key] = Endpoint(key, label.strip(), url)
        used.add(url)
    return items


@dataclass(frozen=True)
class Sample:
    captured: float
    jpeg: bytes
    decoded: int


def frames(endpoint: Endpoint, stop: threading.Event) -> Iterator[Sample]:
    """Timeout-bounded demux. Skip old frames when the decoder is catching up."""
    import cv2

    av = import_module("av")
    options = {
        "rtsp_transport": "tcp",
        "allowed_media_types": "video",
        "analyzeduration": "500000",
        "probesize": "150000",
        "protocol_whitelist": "tcp,rtp,udp,rtsp",
    }
    with av.logging.Capture():
        container = av.open(endpoint.url, format="rtsp", options=options, timeout=(6.0, 4.0))
    with container:
        first = container.streams.video[0]
        first.thread_count = 1
        due = 0.0
        for decoded, picture in enumerate(container.decode(video=0), 1):
            if stop.is_set():
                break
            at = time.monotonic()
            if at < due:
                continue
            if min(picture.width, picture.height) < 32 or max(picture.width, picture.height) > 8192:
                raise ValueError("Unsupported camera resolution")
            # Stay on the wall-clock sampling grid without accumulating a backlog.
            due = max(due, at - 0.5 / TARGET_HZ) + 1.0 / TARGET_HZ if due else at + 1.0 / TARGET_HZ
            scale = min(
                1.0,
                960 / max(picture.width, picture.height),
                (960 * 540 / (picture.width * picture.height)) ** 0.5,
            )
            bgr = picture.reformat(
                width=max(32, round(picture.width * scale)),
                height=max(32, round(picture.height * scale)),
                format="bgr24",
            ).to_ndarray()
            ok, encoded = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise ValueError("Invalid camera image")
            yield Sample(at, encoded.tobytes(), decoded)


class Subscription:
    def __init__(
        self,
        hub: LiveHub,
        endpoint: Endpoint,
        session: str,
        reader: Callable[[Endpoint, threading.Event], Iterator[Sample]],
    ) -> None:
        self.hub = hub
        self.endpoint = endpoint
        self.id = session
        self.reader = reader
        self.condition = threading.Condition()
        self.stop = threading.Event()
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="monitor-" + session[:8])
        self.latest: Sample | None = None
        self.started = time.monotonic()
        self.seen = self.started
        self.ended = 0.0
        self.failure = ""
        self.samples = 0
        self.used = 0
        self.skipped = 0
        self.completed = 0
        self.response: Json = {}
        self.recent: OrderedDict[int, Sample] = OrderedDict()
        self.size = 0
        self.last_result: Sample | None = None

    def _cancel(self, reason: str = "") -> None:
        with self.condition:
            if not self.stop.is_set():
                self.failure = reason
            self.stop.set()
            self.condition.notify_all()

    def _decode(self) -> None:
        try:
            for item in self.reader(self.endpoint, self.stop):
                with self.condition:
                    if self.stop.is_set():
                        return
                    if self.latest and self.latest.captured >= item.captured:
                        continue
                    self.latest = item
                    self.samples += 1
                    self.condition.notify_all()
        except Exception:
            # Device addresses may include credentials. Do not forward decoder errors.
            self._cancel("connection")
        else:
            self._cancel("interrupted")

    def _next(self) -> Sample | None:
        with self.condition:
            while not self.stop.is_set():
                now = time.monotonic()
                if now - self.seen > LEASE:
                    self._cancel("expired")
                    break
                if now - (self.latest.captured if self.latest else self.started) > 12:
                    self._cancel("connection")
                    break
                if self.latest and self.used != self.samples:
                    self.skipped += self.samples - self.used - 1
                    self.used = self.samples
                    return self.latest
                self.condition.wait(0.25)
        return None

    def _run(self) -> None:
        decoder = threading.Thread(target=self._decode, daemon=True, name="rtsp-" + self.id[:8])
        try:
            decoder.start()
            while (item := self._next()) is not None:
                number = self.completed
                before = time.monotonic()
                response = self.hub.frame(
                    self.id, number, item.captured - self.started, item.jpeg, network=True
                )
                after = time.monotonic()
                response.update(
                    lagMs=round((after - item.captured) * 1000, 3),
                    processingMs=round((after - before) * 1000, 3),
                    inputSha256=hashlib.sha256(item.jpeg).hexdigest(),
                    decodedFrame=item.decoded,
                )
                with self.condition:
                    self.response = response
                    self.last_result = item
                    self.recent[number] = item
                    self.size += len(item.jpeg)
                    while len(self.recent) > 180 or self.size > MAX_CACHE:
                        self.size -= len(self.recent.popitem(last=False)[1].jpeg)
                    self.completed += 1
        except Exception:
            self._cancel("analysis")
        finally:
            self._cancel()
            try:
                end = self.hub.finish(self.id, network=True)
                with self.condition:
                    self.response.update(end)
            except Exception:
                self.failure = self.failure or "analysis"
            finally:
                with self.condition:
                    self.ended = time.monotonic()
                    self.done.set()
                    self.condition.notify_all()

    def read(self, after: int = -1, include_image: bool = True) -> Json:
        with self.condition:
            now = time.monotonic()
            self.seen = now
            data = self.response.copy()
            latest = self.latest
            result = self.last_result
            running = bool(self.completed)
            terminal = self.done.is_set()
            status = "ended" if terminal else "running" if running else "starting"
            if self.failure:
                status = "disconnected" if terminal else "stopping"
            elif self.stop.is_set() and not terminal:
                status = "stopping"
            elapsed = (self.ended or now) - self.started
            data.update(
                sessionId=self.id,
                source="rtsp",
                status=status,
                problem=self.failure,
                processed=self.completed,
                fps=round(self.completed / max(elapsed, 0.001), 2),
                elapsed=round(elapsed, 3),
                dropped=self.skipped,
                sampled=self.samples,
                decoded=latest.decoded if latest else 0,
                ageMs=round(1000 * (now - result.captured)) if result else None,
            )
            if latest:
                data["inputAgeMs"] = round(1000 * (now - latest.captured))
            if include_image and not terminal and latest:
                # When inference lags, show a newer unmarked preview, never old boxes on new pixels.
                use_latest = result is None or latest.captured - result.captured > 0.5
                image = latest if use_latest else result
                if image is not None:
                    data["previewId"] = image.decoded
                    data["aligned"] = not use_latest
                    if image.decoded != after:
                        data["preview"] = base64.b64encode(image.jpeg).decode("ascii")
            return data

    def image(self, number: int) -> tuple[bytes, float]:
        with self.condition:
            data = self.recent.get(number)
            if data is None:
                raise HTTPException(404, "Frame unavailable")
            return data.jpeg, data.captured - self.started

    def close(self) -> Json:
        self._cancel()
        if not self.done.wait(100):
            raise HTTPException(504, "Monitor still closing")
        return self.read(include_image=False)


class CameraManager:
    def __init__(
        self,
        hub: LiveHub,
        path: Path | None = None,
        reader: Callable[[Endpoint, threading.Event], Iterator[Sample]] = frames,
    ) -> None:
        self.hub = hub
        self.reader = reader
        self.lock = threading.Lock()
        self.sessions: dict[str, Subscription] = {}
        self.problem = ""
        self.endpoints: dict[str, Endpoint] = {}
        self.starting: set[str] = set()
        self.closed = False
        location = path or Path(
            os.environ.get("FALLGUARD_CAMERA_CATALOG", "artifacts/private/cameras.json")
        )
        try:
            self.endpoints = catalog(location)
            if self.endpoints and reader is frames and find_spec("av") is None:
                self.problem = "decoder"
        except (OSError, ValueError):
            self.problem = "configuration"

    def public(self) -> Json:
        return {
            "network_cameras": [{"id": p.key, "label": p.label} for p in self.endpoints.values()],
            "camera_problem": self.problem,
        }

    def _clear(self) -> None:
        now = time.monotonic()
        for uid, s in list(self.sessions.items()):
            if s.done.is_set() and now - s.ended > FINAL_SECONDS:
                self.sessions.pop(uid)

    def create(self, key: str) -> Json:
        with self.lock:
            if self.closed or self.problem:
                raise HTTPException(503, "Camera service unavailable")
            endpoint = self.endpoints.get(key)
            if endpoint is None:
                raise HTTPException(404, "Unknown camera")
            self._clear()
            if key in self.starting or any(
                s.endpoint.key == key and not s.done.is_set() for s in self.sessions.values()
            ):
                raise HTTPException(409, "Camera already in use")
            if len(self.sessions) + len(self.starting) >= 2 * LIMIT:
                raise HTTPException(429, "Too many camera sessions")
            self.starting.add(key)
        try:
            event = self.hub.start("rtsp", network=True)
            uid = event["sessionId"]
            sub = Subscription(self.hub, endpoint, uid, self.reader)
            try:
                with self.lock:
                    if self.closed:
                        raise HTTPException(503, "Camera service closing")
                    sub.thread.start()
                    self.sessions[uid] = sub
            except Exception:
                self.hub.finish(uid, network=True)
                raise
            return {**event, "status": "starting"}
        finally:
            with self.lock:
                self.starting.discard(key)

    def get(self, uid: str) -> Subscription:
        with self.lock:
            self._clear()
            if uid not in self.sessions:
                raise HTTPException(404, "Camera session expired")
            return self.sessions[uid]

    def release(self, uid: str) -> Json:
        final = self.get(uid).close()
        # The viewer has read the terminal event list. Do not retain frames after release.
        with self.lock:
            self.sessions.pop(uid, None)
        return final

    def sweep(self, shutdown: bool = False) -> None:
        with self.lock:
            self._clear()
            if not shutdown:
                return
            self.closed = True
            active = list(self.sessions.values())
        for sub in active:
            sub._cancel()
        for sub in active:
            sub.done.wait(100)
        with self.lock:
            self.sessions.clear()


def install_network(app: FastAPI, manager: CameraManager, ready: Callable[[], bool]) -> None:
    def start(key: str) -> Json:
        if not ready():
            raise HTTPException(503, "Models unavailable")
        return manager.create(key)

    def read(uid: str, after: int = -1) -> Json:
        return manager.get(uid).read(after)

    def evidence(uid: str, frame: int) -> Response:
        jpeg, at = manager.get(uid).image(frame)
        return Response(jpeg, media_type="image/jpeg", headers={"X-Frame-Time": f"{at:.6f}"})

    app.add_api_route("/api/cameras/{key}/sessions", start, methods=["POST"])
    app.add_api_route("/api/camera-sessions/{uid}", read, methods=["GET"])
    app.add_api_route("/api/camera-sessions/{uid}", manager.release, methods=["DELETE"])
    app.add_api_route("/api/camera-sessions/{uid}/frames/{frame}", evidence, methods=["GET"])
