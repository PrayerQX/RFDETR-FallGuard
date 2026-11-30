#!/usr/bin/env python3
"""Run the frozen Small + ByteTrack + Qwen pipeline once on all CAUCAFall v4 AVI files."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, cast

from validate_1080ti import GPUSampler, memory, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/s4-readiness-20261129"


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def safe_name(value: str) -> str:
    if value in {"", ".", ".."} or any(char in value for char in "/\\:"):
        raise ValueError(f"Unsafe manifest path component: {value!r}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--videos-root", type=Path, required=True)
    parser.add_argument("--overlap-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("External test output must be new and empty")
    manifest = read(args.manifest)
    freeze = read(BASE / "freeze-current-development-pipeline.json")
    selection = read(BASE / "external-source-selection.json")
    overlap = read(args.overlap_audit)
    effective_path = BASE / "effective-config-candidate.json"
    if manifest.get("kind") != "CAUCAFALL_V4_PUBLIC_AVI_METADATA" or len(manifest["videos"]) != 100:
        raise ValueError("Expected complete CAUCAFall v4 public video manifest")
    if sha256(args.manifest) != selection["manifest_sha256"]:
        raise ValueError("Video manifest differs from the preregistered source")
    if sha256(effective_path) != freeze["source_sha256"]["effective_config_candidate"]:
        raise ValueError("Effective pipeline configuration changed")
    if overlap.get("status") != "screening_passed" or overlap.get("manifest_sha256") != sha256(
        args.manifest
    ):
        raise ValueError("Training/development image overlap screening has not passed")
    if overlap.get("flagged_pairs"):
        raise ValueError("Overlap screening contains flagged pairs")

    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from fallguard.config import AppConfig
    from fallguard.detection.rfdetr_adapter import RFDETRDetector
    from fallguard.factory import build_pipeline
    from fallguard.implementation_fingerprint import execution_fingerprint, runtime_core_sha256
    from fallguard.semantic.providers.local_qwen import LocalQwenProvider
    from fallguard.session import make_session_id
    from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
    from fallguard.video import VideoReader

    torch.set_num_threads(4)
    if runtime_core_sha256(ROOT) != freeze["runtime_core_sha256"]:
        raise ValueError("Frozen runtime core changed")
    if (
        sha256(ROOT / "checkpoints/small/checkpoint_best_total.pth")
        != freeze["source_sha256"]["small_checkpoint"]
    ):
        raise ValueError("Frozen Small checkpoint changed")
    if (
        sha256(ROOT / "weights/vlm/Qwen3.5-4B/download-manifest.json")
        != freeze["source_sha256"]["qwen_download_manifest"]
    ):
        raise ValueError("Frozen Qwen manifest changed")

    # Preflight all source bytes before loading models; folder labels never enter the pipeline.
    root = args.videos_root.resolve()
    videos: list[tuple[str, Path]] = []
    for item in manifest["videos"]:
        path = root / safe_name(item["subject"]) / safe_name(item["activity"])
        path = (path / safe_name(item["filename"])).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing or escaped source video: {item['file_id']}")
        if path.stat().st_size != item["size_bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Source video differs from publisher metadata: {item['file_id']}")
        videos.append((item["file_id"], path))
    config = AppConfig.model_validate(read(effective_path))
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output.resolve()
    report: dict[str, Any] = {
        "status": "running",
        "scope": "prospective CAUCAFall v4 video-level external test",
        "source_manifest_sha256": sha256(args.manifest),
        "pipeline_freeze_sha256": sha256(BASE / "freeze-current-development-pipeline.json"),
        "source_selection_sha256": sha256(BASE / "external-source-selection.json"),
        "overlap_audit_sha256": sha256(args.overlap_audit),
        "effective_config_sha256": sha256(effective_path),
        "external_runner_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "runtime_core_sha256": runtime_core_sha256(ROOT),
        "expected_videos": 100,
        "videos": [],
    }
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    detector = None
    provider = None
    try:
        detector = RFDETRDetector(config.detector, device="cuda")
        if config.semantic.local_model_path is None:
            raise ValueError("Local Qwen model path is required")
        provider = LocalQwenProvider(
            config.semantic.local_model_path, model_name=config.semantic.model
        )
        detector.load()
        provider.load()
        for index, (file_id, path) in enumerate(videos, start=1):
            pipeline = build_pipeline(
                config, with_real_frontend=False, keyframe_output_dir=out / "keyframes"
            )
            pipeline.detector = detector
            pipeline.tracker = ByteTrackAdapter(config.tracking)
            pipeline.semantic_router.providers["local_qwen"] = provider
            frame_count = 0
            alerts: list[dict[str, Any]] = []
            assessments: list[dict[str, Any]] = []
            video_start = time.perf_counter()
            result: dict[str, Any] = {"file_id": file_id, "status": "running"}
            try:
                with VideoReader(
                    path, source_id=file_id, session_id=make_session_id("external-once")
                ) as reader:
                    for packet in reader.frames():
                        processed = pipeline.process_frame(packet.image_bgr, packet.metadata)
                        frame_count += 1
                        alerts.extend(item.model_dump(mode="json") for item in processed.alerts)
                        assessments.extend(
                            item.model_dump(mode="json") for item in processed.semantic_assessments
                        )
                finished = pipeline.finish()
                alerts.extend(item.model_dump(mode="json") for item in finished.alerts)
                assessments.extend(
                    item.model_dump(mode="json") for item in finished.semantic_assessments
                )
                if frame_count < 1:
                    raise ValueError("Video decoded zero frames")
                events = [event.model_dump(mode="json") for event in pipeline.all_events()]
                if any(event["metadata"].get("five_view_status") == "pending" for event in events):
                    raise ValueError("Context review remained pending")
                unavailable = sum(alert["semantic_assessment"] is None for alert in alerts)
                provider_errors = sum(
                    event["metadata"].get("five_view_status") == "fallback_provider_error"
                    for event in events
                )
                result.update(
                    status="passed" if unavailable == 0 and provider_errors == 0 else "partial",
                    frames=frame_count,
                    events=events,
                    alerts=alerts,
                    semantic_assessments=assessments,
                    semantic_unavailable_alerts=unavailable,
                    five_view_provider_errors=provider_errors,
                )
            except Exception as exc:
                result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            finally:
                result["wall_seconds"] = time.perf_counter() - video_start
                pipeline.detector = None
                pipeline.semantic_router.providers.pop("local_qwen", None)
                pipeline.close()
                report["videos"].append(result)
                write_json(out / "online-report.json", report)
                print(f"{index}/100 {file_id}: {result['status']}", flush=True)
        report["status"] = (
            "passed"
            if all(video["status"] == "passed" for video in report["videos"])
            else "complete_with_failures"
        )
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        if detector is not None:
            detector.close()
        if provider is not None:
            provider.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (sample["device_used_mib"] for sample in sampler.rows), default=None
        )
        report["cuda_memory"] = memory(torch)
        write_json(out / "online-report.json", report)
        write_json(out / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors})
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
