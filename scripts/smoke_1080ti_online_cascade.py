#!/usr/bin/env python3
"""Exercise one real Small-to-Qwen-to-alert video with fp16 Qwen on 1080 Ti."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from validate_1080ti import GPUSampler, memory, sha256, write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=root / "artifacts/ai-draft-full-1080ti-20261018",
    )
    args = parser.parse_args()
    if (args.bundle_root / "online-cascade-smoke.json").exists():
        parser.error("smoke report already exists; choose a fresh --bundle-root")
    sys.path.insert(0, str(root))
    os.chdir(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from fallguard.config import load_config
    from fallguard.factory import build_pipeline
    from fallguard.semantic.providers.local_qwen import LocalQwenProvider
    from fallguard.session import make_session_id
    from fallguard.video import VideoReader

    torch.set_num_threads(4)
    config_path = root / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    model_path = root / "weights/vlm/Qwen3.5-4B"
    checkpoint = root / "checkpoints/small/checkpoint_best_total.pth"
    manifest = json.loads((args.bundle_root / "draft-manifest.json").read_text(encoding="utf-8"))
    video_id = "subject-1/fall/01"
    record = next(row for row in manifest["records"] if row["video_id"] == video_id)
    video = (
        root
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
        / record["relative_path"]
    )
    output_dir = args.bundle_root
    config = load_config(config_path)
    config.semantic.provider = "local_qwen"
    config.semantic.model = "Qwen3.5-4B"
    config.semantic.local_model_path = model_path
    config.detector.weights_path = checkpoint
    pipeline = build_pipeline(
        config,
        with_real_frontend=True,
        keyframe_output_dir=output_dir / "online-keyframes",
        ablation_mode="full",
    )
    assert pipeline.detector is not None
    provider = pipeline.semantic_router.providers["local_qwen"]
    if not isinstance(provider, LocalQwenProvider):
        raise TypeError("the online cascade smoke check requires LocalQwenProvider")
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    report = {
        "status": "running",
        "evaluation_kind": "ONE_VIDEO_ONLINE_CASCADE_INTEGRATION_SMOKE",
        "formal_ground_truth": False,
        "video_id": video_id,
        "video_sha256": sha256(video),
        "config_sha256": sha256(config_path),
        "small_checkpoint_sha256": sha256(checkpoint),
        "qwen_config_sha256": sha256(model_path / "config.json"),
        "qwen_load_override": "fp16 cuda:0 eager; injected into standard LocalQwenProvider",
    }
    try:
        load_started = time.perf_counter()
        pipeline.detector.load()
        report["small_load_seconds"] = time.perf_counter() - load_started
        load_started = time.perf_counter()
        processor_factory: Any = AutoProcessor
        provider._processor = processor_factory.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        provider._model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        torch.cuda.synchronize()
        report["qwen_load_seconds"] = time.perf_counter() - load_started
        assert {str(parameter.device) for parameter in provider._model.parameters()} == {"cuda:0"}
        event_rows: list[dict[str, Any]] = []
        semantic_rows: list[dict[str, Any]] = []
        alert_rows: list[dict[str, Any]] = []
        frames = 0
        with VideoReader(
            video,
            source_id=config.runtime.source_id,
            session_id=make_session_id("online-cascade-smoke"),
        ) as reader:
            for packet in reader.frames():
                result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                frames += 1
                event_rows.extend(item.model_dump(mode="json") for item in result.events)
                semantic_rows.extend(
                    item.model_dump(mode="json") for item in result.semantic_assessments
                )
                alert_rows.extend(item.model_dump(mode="json") for item in result.alerts)
        final = pipeline.finish()
        semantic_rows.extend(item.model_dump(mode="json") for item in final.semantic_assessments)
        alert_rows.extend(item.model_dump(mode="json") for item in final.alerts)
        event_updates = len(event_rows)
        event_rows = [item.model_dump(mode="json") for item in pipeline.event_manager.all_events()]
        torch.cuda.synchronize()
        report["frames"] = frames
        report["events"] = event_rows
        report["semantic_assessments"] = semantic_rows
        report["alerts"] = alert_rows
        report["event_count"] = len(event_rows)
        report["event_update_count"] = event_updates
        report["semantic_count"] = len(semantic_rows)
        report["alert_count"] = len(alert_rows)
        report["cuda_memory"] = memory(torch)
        report["status"] = "passed" if frames and semantic_rows and alert_rows else "failed"
        if report["status"] == "failed":
            report["error"] = "video produced no frames, semantic assessment, or alert decision"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    finally:
        pipeline.detector.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (row["device_used_mib"] for row in sampler.rows), default=None
        )
        write_json(output_dir / "online-cascade-smoke.json", report)
        write_json(
            output_dir / "online-cascade-gpu-samples.json",
            {"samples": sampler.rows, "errors": sampler.errors},
        )
    print(
        json.dumps(
            {
                key: report.get(key)
                for key in (
                    "status",
                    "error",
                    "frames",
                    "event_count",
                    "semantic_count",
                    "alert_count",
                    "wall_seconds",
                    "device_sampled_peak_used_mib",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
