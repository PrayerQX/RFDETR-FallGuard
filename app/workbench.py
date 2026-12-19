"""Single-user, loopback-only FallGuard monitoring and review service.

Launch from the repository root with python -m app.workbench. Reports imported in
the browser never enter the server or the inference worker.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from app.live_monitor import LIMIT, LiveHub, install_routes, sample_ready
from app.network_camera import CameraManager, install_network
from app.workbench_worker import MODELS, QWEN, checkpoint
from fallguard.device import inspect_device

PUBLIC = Path(__file__).resolve().parent / "product"
ASSETS = {
    "index.html",
    "app.css",
    "app.js",
    "report.js",
    "icon.svg",
    "stream.js",
    "monitor.js",
    "monitor.css",
}
FORMATS = {".mp4", ".webm", ".avi", ".mov", ".mkv", ".m4v"}
MAX_UPLOAD_MB = 512
MAX_BYTES = MAX_UPLOAD_MB * 1024 * 1024
EXPIRY_SECONDS = 3600
ACTIVE = {"running", "queued"}
Json = dict[str, Any]


def qwen_present() -> bool:
    try:
        index = json.loads((QWEN / "model.safetensors.index.json").read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        return bool(shards) and all(
            (QWEN / name).is_file()
            for name in ["config.json", "tokenizer.json", "preprocessor_config.json", *shards]
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


@lru_cache(maxsize=1)
def device_info() -> tuple[bool, str, bool]:
    info = inspect_device("auto")
    runtime = all(
        find_spec(module) is not None
        for module in ("rfdetr", "supervision", "torch", "transformers", "accelerate")
    )
    return (
        info.cuda_available and info.cuda_arch_compatible is not False,
        info.gpu_name or "CPU",
        runtime,
    )


def capabilities() -> Json:
    cuda, name, runtime = device_info()
    weights = {m: checkpoint(m).is_file() for m in MODELS}
    qwen = qwen_present()
    return {
        "ready": cuda and runtime and qwen and any(weights.values()),
        "cuda": cuda,
        "device": name,
        "runtime": runtime,
        "checkpoints": weights,
        "qwen": qwen,
        "models": list(MODELS),
        "default_model": "small" if weights["small"] or not weights["nano"] else "nano",
        "provider": "local_qwen",
        "max_upload_mb": MAX_UPLOAD_MB,
        "version": "1.0",
        "evidence_ttl_seconds": EXPIRY_SECONDS,
    }


@dataclass
class Job:
    mode: str
    model: str
    temp: tempfile.TemporaryDirectory[str]
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    state: str = "queued"
    process: subprocess.Popen[bytes] | None = None
    frames: int = 0
    total: int | None = None
    stage: str = "queued"
    error: str | None = None
    result: Json | None = None
    evidence: list[Json] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    finished: float = 0

    @property
    def root(self) -> Path:
        return Path(self.temp.name)

    def snapshot(self) -> Json:
        self.read_progress()
        return {
            "id": self.uid,
            "status": self.state,
            "stage": self.stage,
            "model": self.model,
            "mode": self.mode,
            "frames": self.frames,
            "total_frames": self.total,
            "result": self.result,
            "error": self.error,
            "evidence": self.evidence,
        }

    def read_progress(self) -> None:
        if self.state not in ACTIVE:
            return
        path = self.root / "progress.json"
        with contextlib.suppress(OSError, ValueError):
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.stage = payload["stage"]
            self.frames = payload["frames"]
            self.total = payload["total_frames"]

    def collect(self, original: str) -> None:
        payload = json.loads((self.root / "output.json").read_text(encoding="utf-8"))
        report = payload["result"]
        if "input_video" in report:
            report["input_video"]["path"] = original
        files = []
        evidence = []
        for i, item in enumerate(payload["evidence"]):
            path = (self.root / item.pop("path")).resolve(strict=True)
            if not path.is_relative_to(self.root.resolve()) or not path.is_file():
                raise ValueError("Unexpected evidence location")
            files.append(path)
            evidence.append({**item, "url": f"/api/jobs/{self.uid}/evidence/{i}"})
        self.result = report
        self.frames = report["frames"]
        self.total = self.frames
        self.files = files
        self.evidence = evidence
        self.state = self.stage = "done"


class Workspace:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()
        self.closed = False
        self.stream_count = 0

    def busy(self) -> bool:
        with self.lock:
            return any(j.state in ACTIVE for j in self.jobs.values())

    def reserve(self, mode: str, model: str) -> Job:
        with self.lock:
            if self.closed or self.busy() or self.stream_count:
                raise HTTPException(409, "Another job is in progress")
            self.root.mkdir(parents=True, exist_ok=True)
            temp = tempfile.TemporaryDirectory(dir=self.root.resolve(), prefix="review-")
            item = Job(mode, model, temp)
            self.jobs[item.uid] = item
            return item

    def find(self, uid: str) -> Job:
        with self.lock:
            if uid not in self.jobs:
                raise HTTPException(404, "Task not found or expired")
            return self.jobs[uid]

    def worker(self, job: Job, filename: str, original: str) -> None:
        source = job.root / filename
        try:
            with (job.root / "worker.log").open("wb") as log:
                with self.lock:
                    if self.closed or job.state != "queued":
                        return
                    job.state = "running"
                    job.stage = "loading"
                    env = {
                        **os.environ,
                        "HF_HUB_OFFLINE": "1",
                        "GRADIO_ANALYTICS_ENABLED": "False",
                        "TOKENIZERS_PARALLELISM": "false",
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "3",
                    }
                    job.process = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "app.workbench_worker",
                            str(job.root),
                            job.mode,
                            job.model,
                            filename,
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                        env=env,
                    )
                code = job.process.wait()
            with self.lock:
                if job.state == "cancelled":
                    return
                job.read_progress()
                if code:
                    raise RuntimeError("Worker failed")
                job.collect(original)
        except Exception:
            with self.lock:
                if job.state != "cancelled":
                    job.error = "Check the video, models and GPU memory."
                    job.state = job.stage = "error"
        finally:
            if filename:
                with contextlib.suppress(OSError):
                    source.unlink(missing_ok=True)
            with self.lock:
                job.finished = time.monotonic()
                if job.state in {"error", "cancelled"}:
                    job.temp.cleanup()

    def discard(self, uid: str) -> Json:
        with self.lock:
            job = self.find(uid)
            active = job.state in ACTIVE
            job.state = job.stage = "cancelled"
            proc = job.process
            if proc and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            if not active or proc is None:
                job.temp.cleanup()
            self.jobs.pop(uid, None)
            return {"id": uid, "status": "cancelled" if active else "deleted"}

    def expire(self) -> None:
        with self.lock:
            for job in list(self.jobs.values()):
                if job.finished and time.monotonic() - job.finished > EXPIRY_SECONDS:
                    self.discard(job.uid)

    def close(self) -> None:
        with self.lock:
            self.closed = True
            for uid in list(self.jobs):
                self.discard(uid)


def is_media(data: bytes) -> bool:
    return (
        data.startswith(b"\x1a\x45\xdf\xa3")
        or (data.startswith(b"RIFF") and data[8:12] == b"AVI ")
        or data[4:8] in {b"ftyp", b"moov", b"wide", b"free", b"mdat"}
    )


def save_upload(upload: UploadFile, destination: Path) -> None:
    size = 0
    with destination.open("xb") as output:
        while chunk := upload.file.read(1024 * 1024):
            if size == 0 and not is_media(chunk):
                raise HTTPException(400, "Unrecognized video container")
            size += len(chunk)
            if size > MAX_BYTES:
                raise HTTPException(413, "Video exceeds the upload limit")
            output.write(chunk)
    if size == 0:
        raise HTTPException(400, "Empty video")


def build_app(root: Path = Path("artifacts/workbench")) -> FastAPI:
    workspace = Workspace(root)
    hub = LiveHub(workspace)
    cameras = CameraManager(hub)

    async def cleanup() -> None:
        while True:
            await asyncio.sleep(60)
            await asyncio.to_thread(workspace.expire)
            await asyncio.to_thread(cameras.sweep)
            await asyncio.to_thread(hub.expire)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        sweep = asyncio.create_task(cleanup())
        try:
            yield
        finally:
            sweep.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sweep
            await asyncio.to_thread(cameras.sweep, True)
            await asyncio.to_thread(workspace.close)
            await asyncio.to_thread(hub.expire, True)

    app = FastAPI(
        title="FallGuard", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan
    )
    app.state.workspace = workspace
    app.state.hub = hub
    app.state.cameras = cameras

    async def protect(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        h = request.headers
        host = h.get("host", "").lower()
        if host.partition(":")[0] not in {"localhost", "127.0.0.1"}:
            return JSONResponse({"detail": "Loopback only"}, status_code=403)
        if h.get("sec-fetch-site", "") == "cross-site" or (
            h.get("origin") and urlsplit(h["origin"]).netloc.lower() != host
        ):
            return JSONResponse({"detail": "Same origin required"}, status_code=403)
        if request.method == "POST":
            length = h.get("content-length", "")
            if not length.isdecimal() or h.get("transfer-encoding"):
                return JSONResponse({"detail": "Content-Length required"}, status_code=411)
            if len(length) > 10 or int(length) > MAX_BYTES + 65536:
                return JSONResponse({"detail": "Video exceeds the upload limit"}, status_code=413)
        response = await call_next(request)
        response.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "X-Frame-Options": "DENY",
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
                "Permissions-Policy": "camera=(self), microphone=(self)",
                "Content-Security-Policy": "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                "media-src 'self' blob:; img-src 'self' blob: data:; "
                "object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            }
        )
        return response

    def status() -> Json:
        return {
            **capabilities(),
            **cameras.public(),
            "busy": workspace.busy() or workspace.stream_count > 0,
            "samples": sample_ready(),
            "streams": workspace.stream_count,
            "stream_limit": LIMIT,
            "camera_profile": hub.profile.name,
        }

    def submit(
        mode: str = Form("real"),
        model: str = Form("small"),
        provider: str = Form("local_qwen"),
        video: UploadFile | None = None,
    ) -> Json:
        if model not in MODELS or mode not in ("real", "mock") or provider != "local_qwen":
            raise HTTPException(400, "Choose a supported model and local processing mode")
        original = ""
        filename = ""
        if mode == "real":
            if not video or not video.filename:
                raise HTTPException(400, "Select a video")
            original = Path(video.filename.replace("\\", "/")).name
            suffix = Path(original).suffix.lower()
            if suffix not in FORMATS:
                raise HTTPException(415, "Unsupported video format")
            state = capabilities()
            if not state["ready"] or not state["checkpoints"][model]:
                raise HTTPException(503, "Model, CUDA or runtime unavailable")
            filename = "input" + suffix
        job = workspace.reserve(mode, model)
        try:
            if video and mode == "real":
                save_upload(video, job.root / filename)
            threading.Thread(
                target=workspace.worker, args=(job, filename, original), daemon=True
            ).start()
        except Exception:
            workspace.discard(job.uid)
            raise
        return {"id": job.uid, "status": "queued"}

    def query(uid: str) -> Json:
        with workspace.lock:
            return workspace.find(uid).snapshot()

    def fetch(uid: str, index: int) -> Response:
        with workspace.lock:
            job = workspace.find(uid)
            if job.state != "done" or not 0 <= index < len(job.files):
                raise HTTPException(404, "Evidence not found")
            file = job.files[index]
            kind = "image/png" if file.suffix.lower() == ".png" else "image/jpeg"
            return Response(file.read_bytes(), media_type=kind)

    def static(asset: str = "index.html") -> FileResponse:
        if asset not in ASSETS or not (PUBLIC / asset).is_file():
            raise HTTPException(404, "Unknown asset")
        media = {
            ".css": "text/css",
            ".js": "text/javascript",
            ".svg": "image/svg+xml",
            ".html": "text/html",
        }
        return FileResponse(PUBLIC / asset, media_type=media[Path(asset).suffix])

    def live_ready() -> bool:
        current = capabilities()
        return bool(current["ready"] and current["checkpoints"]["small"])

    install_routes(app, hub, live_ready)
    install_network(app, cameras, live_ready)
    app.middleware("http")(protect)
    app.add_api_route("/api/status", status, methods=["GET"])
    app.add_api_route("/api/jobs", submit, methods=["POST"], status_code=202)
    app.add_api_route("/api/jobs/{uid}", query, methods=["GET"])
    app.add_api_route("/api/jobs/{uid}", workspace.discard, methods=["DELETE"])
    app.add_api_route("/api/jobs/{uid}/evidence/{index}", fetch, methods=["GET"])
    app.add_api_route("/", static, methods=["GET"])
    app.add_api_route("/{asset}", static, methods=["GET"])
    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(
        description="FallGuard live camera monitoring and video review"
    )
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    uvicorn.run(
        build_app(),
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
        server_header=False,
    )


if __name__ == "__main__":
    main()
