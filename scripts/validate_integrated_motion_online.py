#!/usr/bin/env python3
"""Run real Small, tracking, opt-in motion rechecks and local Qwen on selected videos."""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

from validate_1080ti import GPUSampler, memory, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--all-development", action="store_true")
    parser.add_argument("--require-recheck", action="store_true")
    parser.add_argument("--require-three-views", action="store_true")
    parser.add_argument("--five-views", action="store_true")
    parser.add_argument("--incomplete-context", action="store_true")
    parser.add_argument("--endpoint-dedup", action="store_true")
    parser.add_argument("--endpoint-midpoint", action="store_true")
    parser.add_argument("--cross-track-dedup", action="store_true")
    args = parser.parse_args()
    if args.five_views and not args.require_three_views:
        raise ValueError("Five-view confirmation requires --require-three-views")
    if args.incomplete_context and not args.five_views:
        raise ValueError("Incomplete-view confirmation requires --five-views")
    if (args.endpoint_midpoint or args.cross_track_dedup) and not args.endpoint_dedup:
        raise ValueError("Endpoint midpoint and cross-track dedup require --endpoint-dedup")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from fallguard.config import load_config
    from fallguard.detection.rfdetr_adapter import RFDETRDetector
    from fallguard.factory import build_pipeline
    from fallguard.implementation_fingerprint import execution_fingerprint
    from fallguard.semantic.providers.local_qwen import LocalQwenProvider
    from fallguard.session import make_session_id
    from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
    from fallguard.video import VideoReader

    torch.set_num_threads(4)
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    config_path = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {r["video_id"]: r for r in manifest["records"] if r["subject_id"] in (1, 2, 3)}
    ids = sorted(records if args.all_development else args.video_id)
    if not ids or set(ids) - records.keys():
        raise ValueError("Only S1-S3 videos are allowed")
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output.resolve()
    report: dict[str, Any] = {
        "status": "running",
        "formal_ground_truth": False,
        "scope": "real online Small + ByteTrack + Qwen",
        "manifest_sha256": sha256(manifest_path),
        "base_config_sha256": sha256(config_path),
        "checkpoint_sha256": sha256(ROOT / "checkpoints/small/checkpoint_best_total.pth"),
        "qwen_config_sha256": sha256(ROOT / "weights/vlm/Qwen3.5-4B/config.json"),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "expected_videos": len(ids),
        "videos": [],
    }
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    shared_detector = None
    shared_provider = None
    try:
        config = load_config(config_path)
        config.runtime.device = "cuda"
        config.event.motion_recheck_enabled = True
        config.event.motion_recheck_threshold = 0.1
        config.event.fall_end_estimation_enabled = args.endpoint_dedup
        if args.endpoint_midpoint:
            config.event.fall_end_estimate_position = "stable_midpoint"
        config.alert.deduplicate_episode_alerts = args.endpoint_dedup
        config.alert.deduplicate_cross_track_identity_switch = args.cross_track_dedup
        config.alert.require_complete_views_for_alert = args.require_three_views
        config.semantic.provider = "local_qwen"
        config.semantic.model = "Qwen3.5-4B"
        config.semantic.local_model_path = ROOT / "weights/vlm/Qwen3.5-4B"
        config.semantic.fallback_providers = []
        if args.five_views:
            config.semantic.five_view_confirmation_enabled = True
            config.semantic.max_images = 5
            config.privacy.retain_full_frames = True
            config.semantic.incomplete_context_confirmation_enabled = args.incomplete_context
        config.benchmark.formal = False
        report["effective_config"] = config.model_dump(mode="json")
        shared_detector = RFDETRDetector(config.detector, device="cuda")
        shared_provider = LocalQwenProvider(
            config.semantic.local_model_path, model_name=config.semantic.model
        )
        shared_detector.load()
        shared_provider.load()
        for vid in ids:
            record = records[vid]
            video = (dataset / record["relative_path"]).resolve()
            if not video.is_relative_to(dataset.resolve()) or sha256(video) != record["sha256"]:
                raise ValueError(f"Video hash mismatch: {vid}")
            pipeline = build_pipeline(
                config, with_real_frontend=False, keyframe_output_dir=out / "keyframes"
            )
            pipeline.detector = shared_detector
            pipeline.tracker = ByteTrackAdapter(config.tracking)
            pipeline.semantic_router.providers["local_qwen"] = shared_provider
            frame_count = 0
            alerts: list[dict[str, Any]] = []
            assessments: list[dict[str, Any]] = []
            video_start = time.perf_counter()
            try:
                assert pipeline.detector is not None
                pipeline.detector.load()
                with VideoReader(
                    video, source_id=vid, session_id=make_session_id("motion-online")
                ) as reader:
                    for packet in reader.frames():
                        result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                        frame_count += 1
                        alerts.extend(x.model_dump(mode="json") for x in result.alerts)
                        assessments.extend(
                            x.model_dump(mode="json") for x in result.semantic_assessments
                        )
                final = pipeline.finish()
                alerts.extend(x.model_dump(mode="json") for x in final.alerts)
                assessments.extend(x.model_dump(mode="json") for x in final.semantic_assessments)
                events = [e.model_dump(mode="json") for e in pipeline.all_events()]
                rechecks = [
                    e for e in events if e["metadata"].get("candidate_kind") == "motion_recheck"
                ]
                if frame_count != record["frames"] or (args.require_recheck and not rechecks):
                    raise ValueError(f"Incomplete frames or missing motion recheck for {vid}")
                by_id = {a["event_id"]: a for a in alerts}
                if any(e["event_id"] not in by_id for e in rechecks):
                    raise ValueError("Motion candidate lacks alert decision")
                if any(e["metadata"].get("five_view_status") == "pending" for e in events):
                    raise ValueError("Context review remained pending after the video finished")
                video_result = {
                    "video_id": vid,
                    "status": "passed",
                    "frames": frame_count,
                    "wall_seconds": time.perf_counter() - video_start,
                    "rechecks": rechecks,
                    "events": events,
                    "alerts": alerts,
                    "semantic_assessments": assessments,
                    "semantic_unavailable_alerts": sum(
                        a["semantic_assessment"] is None for a in alerts
                    ),
                    "five_view_provider_errors": sum(
                        e["metadata"].get("five_view_status") == "fallback_provider_error"
                        for e in events
                    ),
                }
                report["videos"].append(video_result)
                print(
                    f"{len(report['videos'])}/{len(ids)} {vid}: {len(rechecks)} rechecks",
                    flush=True,
                )
            finally:
                pipeline.detector = None
                pipeline.semantic_router.providers.pop("local_qwen", None)
                pipeline.close()
            write_json(out / "online-report.json", report)
        report["status"] = (
            "partial"
            if any(
                v["semantic_unavailable_alerts"] or v["five_view_provider_errors"]
                for v in report["videos"]
            )
            else "passed"
        )
    except KeyboardInterrupt:
        report["status"] = "interrupted"
        report["error"] = "interrupted by operator"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if shared_detector is not None:
            shared_detector.close()
        if shared_provider is not None:
            shared_provider.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (r["device_used_mib"] for r in sampler.rows), default=None
        )
        report["cuda_memory"] = memory(torch)
        write_json(out / "online-report.json", report)
        write_json(out / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors})
    print(
        json.dumps(
            {
                "status": report["status"],
                "error": report.get("error"),
                "wall_seconds": report["wall_seconds"],
                "device_sampled_peak_used_mib": report["device_sampled_peak_used_mib"],
            },
            ensure_ascii=False,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
