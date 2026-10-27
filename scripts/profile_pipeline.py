#!/usr/bin/env python3
"""Measure local engineering latency on development clips without annotation gates."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

from fallguard.config import load_config
from fallguard.factory import build_pipeline
from fallguard.implementation_fingerprint import execution_fingerprint
from fallguard.pipeline import AblationMode
from fallguard.session import make_session_id
from fallguard.timing import TimingCollector
from fallguard.video import VideoReader


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def profile_video(
    config_path: Path,
    video: Path,
    video_id: str,
    output_dir: Path,
    ablation: AblationMode,
    max_frames: int | None,
    warmup: int,
) -> dict[str, Any]:
    config = load_config(config_path)
    if config.semantic.provider not in {"none", "local_qwen"} or config.semantic.allow_fallback:
        raise ValueError("engineering profiling requires a local provider without fallback")
    config.benchmark.formal = False
    pipeline = build_pipeline(
        config, with_real_frontend=True, keyframe_output_dir=output_dir, ablation_mode=ablation
    )
    assert pipeline.detector is not None
    timing = TimingCollector()
    process = psutil.Process()
    peak_rss = process.memory_info().rss
    frames = 0
    assessments = 0
    alerts = 0
    torch_module: Any = None
    try:
        try:
            import torch

            if torch.cuda.is_available():
                torch_module = torch
        except ImportError:
            pass
        load_started = time.perf_counter()
        pipeline.detector.load()
        if ablation == "full" and config.semantic.provider == "local_qwen":
            provider: Any = pipeline.semantic_router.providers["local_qwen"]
            provider.load()
        load_seconds = time.perf_counter() - load_started
        with VideoReader(
            video, source_id=video_id, session_id=make_session_id("profile")
        ) as reader:
            # Warm the detector only; the event stream still starts at the first real frame.
            first = next(reader.frames())
            for _ in range(warmup):
                pipeline.detector.predict_frame(first.image_bgr, first.metadata)
            if torch_module is not None:
                torch_module.cuda.synchronize()
                torch_module.cuda.reset_peak_memory_stats()
        started = time.perf_counter()
        with VideoReader(
            video, source_id=video_id, session_id=make_session_id("profile")
        ) as reader:
            stream = iter(reader.frames())
            while max_frames is None or frames < max_frames:
                tick = time.perf_counter()
                try:
                    packet = next(stream)
                except StopIteration:
                    break
                result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                if torch_module is not None:
                    torch_module.cuda.synchronize()
                timing.record("frame_with_decode", (time.perf_counter() - tick) * 1000)
                frames += 1
                assessments += len(result.semantic_assessments)
                alerts += sum(item.should_alert for item in result.alerts)
                peak_rss = max(peak_rss, process.memory_info().rss)
        flush_started = time.perf_counter()
        final = pipeline.finish()
        if torch_module is not None:
            torch_module.cuda.synchronize()
        flush_seconds = time.perf_counter() - flush_started
        assessments += len(final.semantic_assessments)
        alerts += sum(item.should_alert for item in final.alerts)
        elapsed = time.perf_counter() - started
        return {
            "status": "passed",
            "variant": config.detector.model_variant,
            "ablation": ablation,
            "video_id": video_id,
            "frames": frames,
            "load_seconds": load_seconds,
            "warmup_detector_iterations": warmup,
            "wall_seconds_including_decode_and_finish": elapsed,
            "throughput_fps_including_decode_and_finish": frames / elapsed,
            "finish_seconds": flush_seconds,
            "frame_latency": asdict(timing.summary()["frame_with_decode"]),
            "stage_latency": {
                name: asdict(value) for name, value in pipeline.timing.summary().items()
            },
            "candidate_events": len(pipeline.event_manager.all_events()),
            "semantic_assessments": assessments,
            "alerts_emitted": alerts,
            "semantic_provider": config.semantic.provider
            if ablation == "full"
            else "disabled_by_ablation",
            "process_peak_sampled_rss_mib": peak_rss / 1024**2,
            "cuda_peak_allocated_mib": (
                torch_module.cuda.max_memory_allocated() / 1024**2 if torch_module else None
            ),
        }
    finally:
        pipeline.close()
        if torch_module is not None:
            torch_module.cuda.empty_cache()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, action="append", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--video-id", required=True, action="append")
    parser.add_argument(
        "--ablation",
        action="append",
        choices=("detector_only", "detector_tracking", "temporal", "full"),
    )
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.warmup < 0 or (args.max_frames is not None and args.max_frames < 1):
        parser.error("warmup must be nonnegative and max-frames must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("choose a new empty output directory")
    records = {
        row["video_id"]: row
        for row in json.loads(args.manifest.read_text(encoding="utf-8"))["records"]
    }
    if any(
        key not in records or records[key]["subject_id"] not in (1, 2, 3) for key in args.video_id
    ):
        parser.error("only known S1-S3 development videos are permitted")
    ablations = args.ablation or ["detector_only", "detector_tracking", "temporal", "full"]
    args.output_dir.mkdir(parents=True)
    report: dict[str, Any] = {
        "kind": "LOCAL_ENGINEERING_PROFILE",
        "status": "running",
        "formal_accuracy": False,
        "formal_benchmark_eligible": False,
        "annotation_files_read": False,
        "execution_fingerprint": execution_fingerprint(root, Path(__file__)),
        "manifest_sha256": sha256(args.manifest),
        "max_frames": args.max_frames,
        "scope": "selected S1-S3 clips; no claim about deployment-wide accuracy or speed",
        "rows": [],
    }
    output = args.output_dir / "profile.json"
    try:
        for config_index, config_path in enumerate(args.config):
            for key in dict.fromkeys(args.video_id):
                video = (args.dataset_root / records[key]["relative_path"]).resolve()
                if (
                    not video.is_relative_to(args.dataset_root.resolve())
                    or sha256(video) != records[key]["sha256"]
                ):
                    raise ValueError(f"video path/hash mismatch: {key}")
                for ablation in ablations:
                    run_dir = (
                        args.output_dir
                        / f"config-{config_index}"
                        / key.replace("/", "__")
                        / ablation
                    )
                    row = profile_video(
                        config_path, video, key, run_dir, ablation, args.max_frames, args.warmup
                    )
                    row["config_sha256"] = sha256(config_path)
                    row["video_sha256"] = records[key]["sha256"]
                    report["rows"].append(row)
                    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in (
                                    "variant",
                                    "ablation",
                                    "video_id",
                                    "frames",
                                    "throughput_fps_including_decode_and_finish",
                                )
                            }
                        ),
                        flush=True,
                    )
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
