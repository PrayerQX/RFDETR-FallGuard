#!/usr/bin/env python3
"""Run Nano with the frozen Small cascade settings on signed S1-S3 videos."""

from __future__ import annotations

import json
import os
import time
import traceback
from pathlib import Path
from typing import Any, cast

from validate_1080ti import GPUSampler, memory, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/s4-readiness-20261129"
LABELS = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
MANIFEST = ROOT / "data/processed/gmdcsa24/manifest.json"
DATA = (
    ROOT
    / "data/raw/gmdcsa24/extracted"
    / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
)
NANO = ROOT / "checkpoints/nano/checkpoint_best_total.pth"


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-videos", type=int, default=76)
    args = parser.parse_args()
    if not 1 <= args.max_videos <= 76:
        raise ValueError("--max-videos must be in 1..76")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be a new or empty directory")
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
    freeze = read(BASE / "freeze-current-development-pipeline.json")
    release_path = LABELS / "release-approved.json"
    effective_path = BASE / "effective-config-candidate.json"
    for name, path in (
        ("manifest", MANIFEST),
        ("amended_label_release", release_path),
        ("effective_config_candidate", effective_path),
    ):
        if sha256(path) != freeze["source_sha256"][name]:
            raise ValueError(f"Frozen input changed: {name}")
    if runtime_core_sha256(ROOT) != freeze["runtime_core_sha256"]:
        raise ValueError("Runtime core changed since freeze")
    if not NANO.is_file():
        raise FileNotFoundError(NANO)
    release = read(release_path)
    records = {item["video_id"]: item for item in read(MANIFEST)["records"]}
    all_ids = release["included_video_ids"]
    if len(all_ids) != 76 or len(set(all_ids)) != 76 or any(vid not in records for vid in all_ids):
        raise ValueError("Expected exactly 76 signed videos")
    ids = all_ids[: args.max_videos]
    config = AppConfig.model_validate(read(effective_path))
    if config.detector.model_variant != "small":
        raise ValueError("Expected frozen Small source configuration")
    config.detector.model_variant = "nano"
    config.detector.weights_path = NANO
    config.runtime.device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output.resolve()
    report: dict[str, Any] = {
        "status": "running",
        "scope": "signed S1-S3 Nano full cascade with frozen Small settings",
        "formal_independent_test": False,
        "expected_videos": len(ids),
        "manifest_sha256": sha256(MANIFEST),
        "release_sha256": sha256(release_path),
        "source_effective_config_sha256": sha256(effective_path),
        "nano_checkpoint_sha256": sha256(NANO),
        "qwen_config_sha256": sha256(ROOT / "weights/vlm/Qwen3.5-4B/config.json"),
        "runtime_core_sha256": runtime_core_sha256(ROOT),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "effective_config": config.model_dump(mode="json"),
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
        for index, vid in enumerate(ids, start=1):
            record = records[vid]
            video = (DATA / record["relative_path"]).resolve()
            if not video.is_relative_to(DATA.resolve()) or sha256(video) != record["sha256"]:
                raise ValueError(f"Source video hash mismatch: {vid}")
            pipeline = build_pipeline(
                config, with_real_frontend=False, keyframe_output_dir=output / "keyframes"
            )
            pipeline.detector = detector
            pipeline.tracker = ByteTrackAdapter(config.tracking)
            pipeline.semantic_router.providers["local_qwen"] = provider
            frames = 0
            alerts: list[dict[str, Any]] = []
            assessments: list[dict[str, Any]] = []
            video_started = time.perf_counter()
            try:
                with VideoReader(
                    video, source_id=vid, session_id=make_session_id("nano-online")
                ) as reader:
                    for packet in reader.frames():
                        result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                        frames += 1
                        alerts.extend(item.model_dump(mode="json") for item in result.alerts)
                        assessments.extend(
                            item.model_dump(mode="json") for item in result.semantic_assessments
                        )
                final = pipeline.finish()
                alerts.extend(item.model_dump(mode="json") for item in final.alerts)
                assessments.extend(
                    item.model_dump(mode="json") for item in final.semantic_assessments
                )
                events = [item.model_dump(mode="json") for item in pipeline.all_events()]
                if frames != record["frames"]:
                    raise ValueError(f"Decoded frame count mismatch: {vid}")
                if {event["event_id"] for event in events} != {
                    alert["event_id"] for alert in alerts
                }:
                    raise ValueError(f"Event and alert IDs differ: {vid}")
                if any(event["metadata"].get("five_view_status") == "pending" for event in events):
                    raise ValueError(f"Pending five-view confirmation: {vid}")
                report["videos"].append(
                    {
                        "video_id": vid,
                        "status": "passed",
                        "frames": frames,
                        "wall_seconds": time.perf_counter() - video_started,
                        "events": events,
                        "alerts": alerts,
                        "semantic_assessments": assessments,
                        "semantic_unavailable_alerts": sum(
                            alert["semantic_assessment"] is None for alert in alerts
                        ),
                        "five_view_provider_errors": sum(
                            event["metadata"].get("five_view_status") == "fallback_provider_error"
                            for event in events
                        ),
                    }
                )
                write_json(output / "online-report.json", report)
                print(f"{index}/{len(ids)} {vid}", flush=True)
            finally:
                pipeline.detector = None
                pipeline.semantic_router.providers.pop("local_qwen", None)
                pipeline.close()
        report["status"] = "passed" if args.max_videos == 76 else "smoke_passed"
        if any(
            row["semantic_unavailable_alerts"] or row["five_view_provider_errors"]
            for row in report["videos"]
        ):
            report["status"] = "partial"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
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
        write_json(output / "online-report.json", report)
        write_json(output / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors})
    return 0 if report["status"] in {"passed", "smoke_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
