#!/usr/bin/env python3
"""Batch Small inference on S1-S3 with resumable per-video outputs and measured GPU use."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from validate_1080ti import GPUSampler, memory, sha256, write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=root / "data/processed/gmdcsa24/manifest.json"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=root
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml",
    )
    parser.add_argument("--output", type=Path, default=root / "artifacts/batch-1080ti-20261018")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    import torch

    from fallguard.config import load_config
    from fallguard.detection.rfdetr_adapter import RFDETRDetector
    from fallguard.factory import build_pipeline
    from fallguard.implementation_fingerprint import (
        execution_fingerprint,
        pipeline_implementation_sha256,
        require_matching_execution,
    )
    from fallguard.video import VideoReader

    torch.set_num_threads(4)
    config = load_config(args.config)
    if config.detector.weights_path is None:
        raise ValueError("batch inference requires an existing checkpoint path")
    assert config.detector.model_variant == "small"
    assert config.semantic.provider == "none"
    records = [
        r
        for r in json.loads(args.manifest.read_text(encoding="utf-8"))["records"]
        if r["subject_id"] in (1, 2, 3)
    ]
    assert len(records) == 123 and len({r["video_id"] for r in records}) == 123
    report_path = args.output / "report.json"
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.is_file() else {}
    fingerprint = execution_fingerprint(root, Path(__file__))
    if previous:
        require_matching_execution(previous, fingerprint)
        assert previous["manifest_sha256"] == sha256(args.manifest)
        assert previous["checkpoint_sha256"] == sha256(config.detector.weights_path)
        assert previous["config_sha256"] == sha256(args.config)
        assert previous["expected_videos"] == len(records)
    previous_rows = {row["video_id"]: row for row in previous.get("videos", [])}
    if (
        previous.get("status") == "passed"
        and len(previous_rows) == len(records)
        and all(
            (args.output / "detections" / f"{row['video_id']}.jsonl").is_file()
            and (args.output / "events" / f"{row['video_id']}.json").is_file()
            for row in records
        )
    ):
        print(f"Existing complete report: {report_path}", flush=True)
        return 0
    report: dict[str, Any] = {
        "status": "running",
        "scope": "S1-S3",
        "formal_accuracy": False,
        "execution_fingerprint": fingerprint,
        "pipeline_implementation_sha256": pipeline_implementation_sha256(root),
        "manifest_sha256": sha256(args.manifest),
        "checkpoint_sha256": sha256(config.detector.weights_path),
        "config_sha256": sha256(args.config),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "expected_videos": len(records),
        "videos": [],
    }
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    try:
        detector = RFDETRDetector(config.detector, device="cuda")
        load_started = time.perf_counter()
        detector.load()
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - load_started
        for index, record in enumerate(records, start=1):
            source = (args.dataset_root / record["relative_path"]).resolve()
            assert source.is_relative_to(args.dataset_root.resolve())
            assert source.is_file()
            target = args.output / "detections" / f"{record['video_id']}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            events_target = args.output / "events" / f"{record['video_id']}.json"
            if target.is_file() and events_target.is_file():
                lines = target.read_text(encoding="utf-8").splitlines()
                if len(lines) == record["frames"]:
                    event_row = json.loads(events_target.read_text(encoding="utf-8"))
                    prior = previous_rows.get(record["video_id"])
                    if prior and prior.get("status") == "passed":
                        assert prior["frames"] == len(lines)
                        assert prior["predicted_event_count"] == event_row["predicted_event_count"]
                        report["videos"].append(prior)
                    else:
                        raise ValueError("Cached video has no matching completed run record")
                    continue
            pipeline = build_pipeline(
                config,
                with_real_frontend=True,
                keyframe_output_dir=args.output / "keyframes",
                ablation_mode="temporal",
            )
            assert pipeline.tracker is not None
            pipeline.detector = detector
            pipeline.tracker.load()
            temporary = target.with_suffix(".jsonl.part")
            classes: Counter[str] = Counter()
            frames = frames_with_detection = detections = 0
            prediction_seconds = 0.0
            video_start = time.perf_counter()
            with (
                VideoReader(
                    source, source_id=record["video_id"], session_id="batch-1080ti"
                ) as reader,
                temporary.open("w", encoding="utf-8") as stream,
            ):
                for packet in reader.frames():
                    start = time.perf_counter()
                    result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                    found = result.detections
                    torch.cuda.synchronize()
                    prediction_seconds += time.perf_counter() - start
                    frames += 1
                    frames_with_detection += bool(found)
                    detections += len(found)
                    for d in found:
                        assert d.class_name in config.detector.class_names.values()
                        assert math.isfinite(d.confidence) and all(
                            math.isfinite(v) for v in d.bbox_xyxy
                        )
                        classes[d.class_name] += 1
                    stream.write(
                        json.dumps(
                            {
                                "frame_id": packet.metadata.frame_id,
                                "detections": [d.model_dump(mode="json") for d in found],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            assert frames == record["frames"], (record["video_id"], frames, record["frames"])
            pipeline.finish()
            temporary.replace(target)
            events = [
                event.model_dump(mode="json") for event in pipeline.event_manager.all_events()
            ]
            events_target.parent.mkdir(parents=True, exist_ok=True)
            write_json(
                events_target,
                {
                    "video_id": record["video_id"],
                    "predicted_event_count": len(events),
                    "events": events,
                },
            )
            report["videos"].append(
                {
                    "video_id": record["video_id"],
                    "frames": frames,
                    "frames_with_detection": frames_with_detection,
                    "detections": detections,
                    "classes": dict(classes),
                    "prediction_seconds": prediction_seconds,
                    "wall_seconds": time.perf_counter() - video_start,
                    "status": "passed",
                    "output": str(target),
                    "predicted_event_count": len(events),
                    "event_output": str(events_target),
                }
            )
            write_json(report_path, report)
            print(
                f"{index}/{len(records)} {record['video_id']}: "
                f"{frames} frames, {detections} detections, "
                f"{len(events)} events, {prediction_seconds:.2f}s pipeline",
                flush=True,
            )
        report["status"] = "passed"
        report["total_frames"] = sum(v["frames"] for v in report["videos"])
        report["total_detections"] = sum(v.get("detections", 0) for v in report["videos"])
        report["total_prediction_seconds"] = sum(
            v.get("prediction_seconds", 0) for v in report["videos"]
        )
        report["mean_inference_fps"] = report["total_frames"] / report["total_prediction_seconds"]
        report["cuda_memory"] = memory(torch)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = previous.get("wall_seconds", 0.0) + time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (r["device_used_mib"] for r in sampler.rows),
            default=previous.get("device_sampled_peak_used_mib"),
        )
        write_json(
            args.output / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors}
        )
        write_json(report_path, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
