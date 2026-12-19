"""Short-lived, offline worker. The HTTP process never loads an inference pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from fallguard.config import AppConfig, load_config

MODELS = ("small", "nano")
FROZEN = Path("configs/runtime/1080ti-current-frozen.yaml")
QWEN = Path("weights/vlm/Qwen3.5-4B")


def checkpoint(model: str) -> Path:
    if model not in MODELS:
        raise ValueError("Unknown detector")
    return Path("checkpoints") / model / "checkpoint_best_total.pth"


def local_config(model: str) -> AppConfig:
    """Keep the published gate and temporal parameters. Resolve paths on this host."""
    config = load_config(FROZEN)
    config.detector = config.detector.model_validate(
        {
            **config.detector.model_dump(),
            "model_variant": model,
            "weights_path": checkpoint(model),
            "allow_weight_download": False,
        }
    )
    config.semantic = config.semantic.model_validate(
        {
            **config.semantic.model_dump(),
            "local_model_path": QWEN,
            "provider": "local_qwen",
            "fallback_providers": [],
            "allow_fallback": False,
            "allow_cloud_images": False,
            "allow_mock": False,
        }
    )
    return config


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def collect_evidence(report: dict[str, Any], folder: Path) -> list[dict[str, Any]]:
    """Accept only the worker's own images. The browser never submits a path or manifest."""
    evidence = []
    root = folder.resolve()

    def collect(
        event_id: str, role: str, kind: str, frame: int | None, path: str, expected: str
    ) -> str:
        image = Path(path).resolve(strict=True)
        if (
            not image.is_relative_to(root)
            or image.suffix.lower() not in {".jpg", ".png", ".jpeg"}
            or not image.is_file()
            or digest(image) != expected
        ):
            raise ValueError("Evidence verification failed")
        relative = image.relative_to(root).as_posix()
        evidence.append(
            {
                "event_id": event_id,
                "role": role,
                "frame_id": frame,
                "kind": kind,
                "path": relative,
                "sha256": expected,
            }
        )
        return relative

    for event in report["events"]:
        uid = event["event_id"]
        meta = event["metadata"]
        for keyframe in event["keyframes"]:
            for kind in ("full_frame", "person_crop"):
                ref = keyframe.get(kind)
                if ref and ref.get("retained") and ref.get("path"):
                    ref["path"] = collect(
                        uid,
                        keyframe["role"],
                        kind,
                        keyframe["frame_id"],
                        ref["path"],
                        ref["sha256"],
                    )
        for side in ("before", "after"):
            key = "five_view_" + side
            value = meta.get(key + "_path")
            if value and meta.get("five_view_status") == "verified":
                match = re.search(r"-(\d+)\.jpe?g$", str(value))
                meta[key + "_path"] = collect(
                    uid,
                    "scene_" + side,
                    "full_frame",
                    int(match[1]) if match else None,
                    str(value),
                    meta[key + "_sha256"],
                )
            elif value:
                meta.pop(key + "_path", None)
    return evidence


def run(folder: Path, mode: str, model: str, filename: str) -> None:
    from fallguard.mock_run import run_mock_vertical_slice
    from fallguard.session import make_session_id

    config = local_config(model)
    run_id = make_session_id("review")
    frames = 0
    total: int | None = None
    progress_file = folder / "progress.json"

    def progress(stage: str) -> None:
        write_json(progress_file, {"stage": stage, "frames": frames, "total_frames": total})

    progress("loading")
    report: dict[str, Any] = {
        "mode": mode.upper(),
        "session_id": run_id,
        "formal_benchmark_eligible": False,
        "detector_model": model if mode == "real" else None,
        "semantic_provider": "local_qwen" if mode == "real" else "mock",
    }
    if mode == "mock":
        config.semantic.provider = "mock"
        config.semantic.allow_mock = True
        data = run_mock_vertical_slice(config, folder)
        events = data.events
        alerts = list(data.alerts)
        frames = total = 13
    elif mode == "real":
        import cv2
        import torch

        from fallguard.factory import build_pipeline
        from fallguard.video import VideoReader

        torch.set_num_threads(3)
        source = folder / filename
        cap = cv2.VideoCapture(str(source))
        try:
            if not cap.isOpened():
                raise ValueError("Cannot open the supplied video")
            estimate = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            total = int(estimate) if 0 < estimate < 100_000_000 else None
        finally:
            cap.release()
        report["input_video"] = {"path": filename, "sha256": digest(source)}
        report["checkpoint_sha256"] = digest(checkpoint(model))
        report["config_sha256"] = hashlib.sha256(
            json.dumps(config.model_dump(mode="json"), sort_keys=True).encode()
        ).hexdigest()
        progress("loading")
        pipeline = build_pipeline(
            config, with_real_frontend=True, keyframe_output_dir=folder, cloud_image_consent=False
        )
        try:
            if pipeline.detector is None:
                raise RuntimeError("Detector is unavailable")
            pipeline.detector.load()
            alerts = []
            with VideoReader(
                source, source_id=config.runtime.source_id, session_id=run_id
            ) as reader:
                report["fps"] = reader.fps
                progress("analyzing")
                for packet in reader.frames():
                    result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                    frames += 1
                    alerts.extend(result.alerts)
                    if frames == 1 or frames % 10 == 0 or frames == total:
                        progress("analyzing")
            progress("finalizing")
            alerts.extend(pipeline.finish().alerts)
            events = list(pipeline.all_events())
        finally:
            pipeline.close()
    else:
        raise ValueError("Unknown mode")

    report["frames"] = frames
    report["events"] = [x.model_dump(mode="json") for x in events]
    report["alerts"] = [x.model_dump(mode="json") for x in alerts]
    if (
        len(alerts) != len(events)
        or {a["event_id"] for a in report["alerts"]} != {e["event_id"] for e in report["events"]}
        or any(
            not a["semantic_assessment"]["provider_success"]
            or not a["semantic_assessment"]["schema_valid"]
            for a in report["alerts"]
        )
    ):
        raise ValueError("Incomplete semantic assessment")
    progress("finalizing")
    evidence = collect_evidence(report, folder)
    write_json(folder / "output.json", {"result": report, "evidence": evidence})


if __name__ == "__main__":
    os.environ.update(
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        GRADIO_ANALYTICS_ENABLED="False",
        TOKENIZERS_PARALLELISM="false",
    )
    run(Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4])
