"""Offline tests for camera isolation, bounded processing and ordered event delivery."""

from __future__ import annotations

import base64
import importlib
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

api = pytest.importorskip("fastapi")
net = importlib.import_module("app.network_camera")
live = importlib.import_module("app.live_monitor")
entry = {"id": "east-1", "label": "East", "url": "rtsp://private:only@127.0.0.1:8554/east"}


def config(path: Path, data: Any) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "data",
    [
        None,
        {"key": entry},
        [entry, entry],
        [entry, {**entry, "id": "other"}],
        [{**entry, "url": "file:///tmp/not-a-camera"}],
        [{**entry, "url": "rtsp://"}],
        [{**entry, "url": "rtsp://server:65536/path"}],
        [{**entry, "label": entry["url"]}],
        [{**entry, "id": "../cam"}],
        [{**entry, "label": "\n"}],
        [{**entry, "url": "rtsp://host/a b"}],
        [{**entry, "extra": "not expected"}],
    ],
)
def test_invalid_catalog_fails_closed(tmp_path: Path, data: Any) -> None:
    path = config(tmp_path / "catalog.json", data)
    with pytest.raises(ValueError):
        net.catalog(path)
    manager = net.CameraManager(None, path)
    assert manager.public() == {"network_cameras": [], "camera_problem": "configuration"}
    with pytest.raises(api.HTTPException) as error:
        manager.create("east-1")
    assert error.value.status_code == 503


def test_optional_camera_catalog(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "cameras.json"
    assert net.catalog(path) == {}
    config(path, [entry])
    camera = net.catalog(path)["east-1"]
    assert "private" not in repr(camera)
    monkeypatch.setattr(net, "find_spec", lambda _: None)
    manager = net.CameraManager(None, path)
    assert manager.public() == {
        "network_cameras": [{"id": "east-1", "label": "East"}],
        "camera_problem": "decoder",
    }


class Hub:
    def __init__(self) -> None:
        self.submitted: list[tuple[int, bytes]] = []
        self.ended: list[str] = []
        self.permit = threading.Event()

    def start(self, source: str, *, network: bool) -> dict[str, str]:
        assert source == "rtsp" and network
        return {"sessionId": "test", "source": source}

    def frame(self, uid: str, fid: int, stamp: float, image: bytes, *, network: bool) -> dict:
        assert network and uid == "test" and stamp >= 0
        self.submitted.append((fid, image))
        assert self.permit.wait(timeout=4)
        return {"tracks": [], "events": [], "frameId": fid, "sourceTime": stamp}

    def finish(self, uid: str, *, network: bool) -> dict:
        assert network
        self.ended.append(uid)
        return {"events": [{"id": "terminal", "alert": True}]}


def test_latest_frame_and_teardown(tmp_path: Path) -> None:
    hub = Hub()
    ready = threading.Event()

    def source(cam: Any, stop: threading.Event) -> Iterator[Any]:
        yield net.Sample(time.monotonic(), b"start", 1)
        until = time.monotonic() + 3
        while not hub.submitted and time.monotonic() < until:
            stop.wait(0.002)
        base = time.monotonic()
        yield net.Sample(base, b"discard", 2)
        yield net.Sample(base + 0.001, b"end", 3)
        ready.set()
        stop.wait(6)

    manager = net.CameraManager(hub, config(tmp_path / "catalog.json", [entry]), source)
    with pytest.raises(api.HTTPException) as unknown:
        manager.create("unknown")
    assert unknown.value.status_code == 404
    session = manager.create("east-1")["sessionId"]
    try:
        with pytest.raises(api.HTTPException) as duplicate:
            manager.create("east-1")
        assert duplicate.value.status_code == 409
        sub = manager.get(session)
        assert ready.wait(4)
        assert not sub.read()["aligned"]
        hub.permit.set()
        with sub.condition:
            assert sub.condition.wait_for(lambda: sub.completed == 2, timeout=3)
        item = sub.read()
        assert item["dropped"] == 1 and item["sampled"] == 3
        assert item["previewId"] == item["decodedFrame"] == 3 and item["aligned"]
        assert "preview" not in sub.read(3)
        assert base64.b64decode(item["preview"]) == b"end"
        assert sub.image(0)[0] == b"start"
        assert sub.image(1) == (b"end", item["sourceTime"])
        with pytest.raises(api.HTTPException):
            sub.image(2)
        assert hub.submitted == [(0, b"start"), (1, b"end")]
        final = manager.release(session)
        assert final["status"] == "ended" and "preview" not in final
        assert final["events"][0]["id"] == "terminal" and hub.ended == [session]
        with pytest.raises(api.HTTPException):
            manager.get(session)
    finally:
        hub.permit.set()
        manager.sweep(True)


def test_read_failure_is_redacted(tmp_path: Path) -> None:
    def failed(cam: Any, stop: threading.Event) -> Iterator[Any]:
        raise RuntimeError(cam.url)

    hub = Hub()
    mgr = net.CameraManager(hub, config(tmp_path / "catalog.json", [entry]), failed)
    sid = mgr.create("east-1")["sessionId"]
    assert mgr.get(sid).done.wait(3)
    end = mgr.release(sid)
    assert end["status"] == "disconnected" and end["problem"] == "connection"
    assert "private" not in json.dumps(end)
    assert hub.ended == [sid]


def test_viewer_lease_expires_without_polling(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(net, "LEASE", 0.1)

    def source(cam: Any, stop: threading.Event) -> Iterator[Any]:
        yield net.Sample(time.monotonic(), b"one", 1)
        stop.wait(3)

    hub = Hub()
    hub.permit.set()
    mgr = net.CameraManager(hub, config(tmp_path / "catalog.json", [entry]), source)
    sid = mgr.create("east-1")["sessionId"]
    assert mgr.get(sid).done.wait(3)
    assert mgr.get(sid).read()["problem"] == "expired"
    assert hub.ended == [sid]
    monkeypatch.setattr(net, "FINAL_SECONDS", 0.0)
    mgr.sweep()
    assert not mgr.sessions


def test_sessions_do_not_accept_a_different_transport() -> None:
    h = live.LiveHub(None)
    with pytest.raises(api.HTTPException) as error:
        h.start("rtsp")
    assert error.value.status_code == 400
    with pytest.raises(api.HTTPException):
        h.start("file", network=True)
    h.channels["rtsp"] = SimpleNamespace(serial=threading.Lock(), source="rtsp")
    with pytest.raises(api.HTTPException) as mismatch:
        h.frame("rtsp", 1, 1.0, b"")
    assert mismatch.value.status_code == 409
    with pytest.raises(api.HTTPException):
        h.finish("rtsp")
    assert "rtsp" in h.channels


def test_slow_review_preserves_order_without_blocking_tracking() -> None:
    pause = threading.Event()
    started = threading.Event()
    seen = []

    def take(job: Any) -> list[dict]:
        started.set()
        assert pause.wait(4)
        seen.append(job.metadata.frame_id)
        return [{"id": job.metadata.frame_id}]

    review = live.OrderedReview(take)
    try:
        for i in range(12):
            review.submit(live.Observation(SimpleNamespace(frame_id=i), b"ref", []))
        assert started.wait(2)
        assert review.snapshot() == ([], -1, 0)
    finally:
        pause.set()
        review.close(flush=True)
    assert review.snapshot() == ([{"id": 11}], 11, 12)
    assert seen == list(range(12)) and not review.thread.is_alive()
    with pytest.raises(RuntimeError):
        review.submit(live.Observation(None, b"", []))


def test_review_failure_is_reported() -> None:
    def failed(job: Any) -> list[dict]:
        raise ValueError("bad frame")

    review = live.OrderedReview(failed)
    review.submit(live.Observation(SimpleNamespace(frame_id=0), b"1", []))
    with pytest.raises(RuntimeError):
        review.close(flush=True)
    with pytest.raises(RuntimeError):
        review.snapshot()
    assert not review.thread.is_alive()


def test_corrupt_review_frame_never_reaches_pipeline() -> None:
    pytest.importorskip("cv2")

    def unexpected(*args: Any) -> None:
        pytest.fail("Undecodable images must be rejected before review")

    channel = SimpleNamespace(pipeline=SimpleNamespace(process_tracked=unexpected))
    bad = live.Observation(SimpleNamespace(frame_id=0), b"corrupt frame", [])
    with pytest.raises(ValueError, match="Undecodable camera review frame"):
        live.Channel._consume(channel, bad)
