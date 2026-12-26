"""The review service is optional. These tests need neither video data nor a GPU."""

from __future__ import annotations

import hashlib
import importlib
import time
from pathlib import Path
from typing import Any

import pytest

from app.workbench_worker import collect_evidence, local_config


def test_portable_frozen_config() -> None:
    small = local_config("small")
    nano = local_config("nano")
    assert small.detector.weights_path == Path("checkpoints/small/checkpoint_best_total.pth")
    assert nano.detector.weights_path == Path("checkpoints/nano/checkpoint_best_total.pth")
    assert small.model_dump(exclude={"detector"}) == nano.model_dump(exclude={"detector"})
    assert not small.semantic.allow_fallback and not small.semantic.allow_mock
    assert small.semantic.provider == "local_qwen" and not small.semantic.allow_cloud_images
    assert small.event.motion_recheck_enabled and small.alert.deduplicate_episode_alerts
    with pytest.raises(ValueError):
        local_config("other")


def test_only_original_worker_images(tmp_path: Path) -> None:
    folder = tmp_path / "job"
    folder.mkdir()
    shot = tmp_path / "not-the-job.jpg"
    shot.write_bytes(b"outside this job")
    ref = {
        "path": str(shot),
        "sha256": hashlib.sha256(shot.read_bytes()).hexdigest(),
        "retained": True,
    }
    keyframe = {"role": "before", "frame_id": 3, "person_crop": ref}
    report = {"events": [{"event_id": "1", "keyframes": [keyframe], "metadata": {}}]}
    with pytest.raises(ValueError):
        collect_evidence(report, folder)
    img = folder / "image.jpg"
    img.write_bytes(b"different")
    ref["path"] = str(img)
    with pytest.raises(ValueError):
        collect_evidence(report, folder)


@pytest.fixture
def web() -> Any:
    pytest.importorskip("fastapi")
    pytest.importorskip("multipart")
    return importlib.import_module("app.workbench")


def client_for(web: Any, root: Path) -> Any:
    http = importlib.import_module("fastapi.testclient")
    return http.TestClient(web.build_app(root), base_url="http://127.0.0.1:7861")


def test_workbench_offline_end_to_end(web: Any, tmp_path: Path) -> None:
    with client_for(web, tmp_path) as client:
        response = client.post("/api/jobs", data={"mode": "mock", "provider": "local_qwen"})
        assert response.status_code == 202
        url = "/api/jobs/" + response.json()["id"]
        deadline = time.monotonic() + 55
        while time.monotonic() < deadline:
            job = client.get(url).json()
            if job["status"] not in {"running", "queued"}:
                break
            time.sleep(0.15)
        else:
            pytest.fail("Mock worker took too long")
        assert job["status"] == "done", job["error"]
        assert job["result"]["mode"] == "MOCK"
        assert job["frames"] == 13 and len(job["result"]["events"]) == 1
        assert job["result"]["formal_benchmark_eligible"] is False
        assert len(job["evidence"]) == 6
        for ref in job["evidence"]:
            image = client.get(ref["url"])
            assert image.status_code == 200
            assert hashlib.sha256(image.content).hexdigest() == ref["sha256"]
        assert client.get(url + "/evidence/-1").status_code == 404
        assert client.get(url + "/evidence/100").status_code == 404
        assert client.delete(url).status_code == 200
        assert client.get(url).status_code == 404
        assert client.get(job["evidence"][0]["url"]).status_code == 404
    assert not list(tmp_path.iterdir())


def test_invalid_jobs_and_origin(web: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        web, "capabilities", lambda: {"ready": True, "checkpoints": {"small": True}}
    )
    with client_for(web, tmp_path) as client:
        assert client.post("/api/jobs", data={"mode": "real"}).status_code == 400
        assert client.post("/api/jobs", data={"model": "other"}).status_code == 400
        assert client.post("/api/jobs", data={"provider": "cloud"}).status_code == 400
        for name, code in [("blank.mp4", 400), ("data.json", 415), ("fail.mov", 400)]:
            r = client.post("/api/jobs", files={"video": (name, b"bad content")})
            assert r.status_code == code
        assert (
            client.post("/api/jobs", headers={"origin": "https://invalid.test"}).status_code == 403
        )
        assert client.get("/api/status", headers={"host": "invalid.test"}).status_code == 403
        assert client.get("/workbench.py").status_code == 404
        assert client.get("/api/jobs/unknown").status_code == 404
    assert not list(tmp_path.iterdir())


def test_queue_cancel_expiry(web: Any, tmp_path: Path) -> None:
    with client_for(web, tmp_path) as client:
        pool = client.app.state.workspace
        job = pool.reserve("mock", "small")
        assert client.post("/api/jobs", data={"mode": "mock"}).status_code == 409
        assert client.delete("/api/jobs/" + job.uid).json()["status"] == "cancelled"
        assert not job.root.exists()
        done = pool.reserve("mock", "small")
        done.state = "done"
        done.finished = time.monotonic() - web.EXPIRY_SECONDS - 1
        pool.expire()
        assert not done.root.exists()
        assert not pool.busy()
        assert client.get("/api/jobs/" + done.uid).status_code == 404


def test_overlap_is_a_review_hint_not_a_merge(web: Any) -> None:
    live = importlib.import_module("app.live_monitor")
    assert live.shared_area([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert live.shared_area([0, 0, 10, 10], [10, 0, 20, 10]) == 0
    assert live.shared_area([0, 0, 10, 10], [0, 0, 10, 5]) == 0.5
    first = {
        "id": "a",
        "track": 1,
        "startFrame": 31,
        "endFrame": 43,
        "decidedAt": "2026-12-19T01:02:00Z",
        "alert": True,
    }
    second = {
        **first,
        "id": "b",
        "track": 2,
        "startFrame": 34,
        "endFrame": 67,
        "decidedAt": "2026-12-19T01:02:02Z",
    }
    for overlaps in ({}, {(1, 2): [(32, 1.0)]}, {(1, 2): [(44, 1.0)]}, {(1, 3): [(34, 1.0)]}):
        live.flag_overlaps([second, first], overlaps)
        assert "possibleDuplicateOf" not in second
    live.flag_overlaps([second, first], {(1, 2): [(34, 1.0)]})
    assert second["possibleDuplicateOf"] == "a"
    assert second["overlapFrame"] == 34
    assert first["alert"] is True and second["alert"] is True


def test_stream_guards(web: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        web, "capabilities", lambda: {"ready": False, "checkpoints": {"small": False}}
    )
    with client_for(web, tmp_path) as client:
        assert client.get("/api/status").json()["streams"] == 0
        assert client.get("/api/samples/unknown/video").status_code == 404
        assert client.get("/api/samples/fall/unknown").status_code == 404
        assert client.post("/api/streams?source=camera").status_code == 503
        assert client.put("/api/streams/absent?at=0&frame=0", content=b"bad").status_code == 400
        assert client.delete("/api/streams/absent").status_code == 404
        monkeypatch.setattr(
            web, "capabilities", lambda: {"ready": True, "checkpoints": {"small": True}}
        )
        assert client.post("/api/streams?source=unknown").status_code == 400
        ws = client.app.state.workspace
        ws.stream_count = web.LIMIT
        assert client.post("/api/streams?source=file").status_code == 429
        assert client.post("/api/jobs", data={"mode": "mock"}).status_code == 409
        ws.stream_count = 0
        pending = ws.reserve("mock", "small")
        assert client.post("/api/streams?source=file").status_code == 409
        ws.discard(pending.uid)


def test_context_frame_references(web: Any) -> None:
    live = importlib.import_module("app.live_monitor")
    verified = {
        "five_view_status": "verified",
        "five_view_before_path": "/path/ev/five-context-before-0.jpg",
        "five_view_after_path": "folder\\ev\\five-context-after-178.jpg",
    }
    assert live.context_frames(verified) == [0, 178]
    assert live.context_frames({}) == []
    for key, value in (
        ("five_view_status", "pending"),
        ("five_view_status", "fallback_provider_error"),
        ("five_view_after_path", "bad-178.jpg"),
        ("five_view_after_path", ""),
        ("five_view_after_path", "five-context-before-178.jpg"),
        ("five_view_after_path", "five-context-after-0.jpg"),
        ("five_view_before_path", "five-context-before-179.jpg"),
    ):
        assert live.context_frames({**verified, key: value}) == []
