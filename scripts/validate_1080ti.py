#!/usr/bin/env python3
"""Run one measured, offline GPU smoke stage in the isolated Pascal environment.

Run cuda, small, then qwen in separate processes to release GPU memory between stages.
These checks establish runtime compatibility, not model accuracy or a formal benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class GPUSampler:
    """Whole-device used memory; includes desktop/driver, sampled about once a second."""

    def __init__(self) -> None:
        self.rows: list[dict[str, float | int]] = []
        self.errors: list[str] = []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self) -> None:
        while not self.stop.is_set():
            try:
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    check=True,
                    timeout=5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                memory, utilization = result.stdout.strip().splitlines()[0].split(",")
                self.rows.append(
                    {
                        "monotonic_seconds": time.perf_counter(),
                        "device_used_mib": int(memory),
                        "utilization_percent": int(utilization),
                    }
                )
            except Exception as exc:
                self.errors.append(str(exc))
            self.stop.wait(1)


def memory(torch: Any) -> dict[str, float]:
    return {
        "allocated_mib": torch.cuda.memory_allocated() / 2**20,
        "reserved_mib": torch.cuda.memory_reserved() / 2**20,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
    }


def cuda_stage(torch: Any, args: argparse.Namespace, report: dict[str, Any]) -> None:
    torch.manual_seed(1080)
    cpu_a = torch.randn(512, 512)
    cpu_b = torch.randn(512, 512)
    reference = cpu_a @ cpu_b
    start = time.perf_counter()
    a, b = cpu_a.cuda(), cpu_b.cuda()
    actual = a @ b
    torch.cuda.synchronize()
    report["first_matmul_seconds"] = time.perf_counter() - start
    report["max_absolute_error"] = (actual.cpu() - reference).abs().max().item()
    torch.testing.assert_close(actual.cpu(), reference, rtol=1e-4, atol=1e-4)
    x = torch.randn(2048, 2048, device="cuda")
    for _ in range(3):
        _ = x @ x
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(20):
        y = x @ x
    torch.cuda.synchronize()
    report["matmul_2048_20_iterations_seconds"] = time.perf_counter() - start
    report["finite_output"] = bool(torch.isfinite(y).all().item())
    assert report["finite_output"]
    report["memory"] = memory(torch)


def small_stage(torch: Any, args: argparse.Namespace, report: dict[str, Any]) -> None:
    import cv2

    from fallguard.config import load_config
    from fallguard.detection.rfdetr_adapter import RFDETRDetector
    from fallguard.video import VideoReader
    from fallguard.visualization import draw_detections

    config = load_config(args.config)
    if config.detector.weights_path is None:
        raise ValueError("the Small smoke check requires an existing checkpoint path")
    report["checkpoint_sha256"] = sha256(config.detector.weights_path)
    report["video_sha256"] = sha256(args.video)
    report["video"] = str(args.video.resolve())
    report["dtype"] = "float32"
    detector = RFDETRDetector(config.detector, device="cuda")
    start = time.perf_counter()
    detector.load()
    torch.cuda.synchronize()
    report["load_seconds"] = time.perf_counter() - start
    report["load_memory"] = memory(torch)
    with VideoReader(args.video, source_id="subject-1/adl/01", session_id="1080ti-smoke") as reader:
        first = next(reader.frames())
        start = time.perf_counter()
        for _ in range(3):
            detector.predict_frame(first.image_bgr, first.metadata)
        torch.cuda.synchronize()
        report["warmup_3_frames_seconds"] = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    durations: list[float] = []
    classes: Counter[str] = Counter()
    frames_with_detections = 0
    writer = None
    start = time.perf_counter()
    try:
        with (
            VideoReader(
                args.video, source_id="subject-1/adl/01", session_id="1080ti-smoke"
            ) as reader,
            (args.output / "small-detections.jsonl").open("w", encoding="utf-8") as stream,
        ):
            for packet in reader.frames():
                torch.cuda.synchronize()
                frame_start = time.perf_counter()
                detections = detector.predict_frame(packet.image_bgr, packet.metadata)
                torch.cuda.synchronize()
                durations.append(time.perf_counter() - frame_start)
                frames_with_detections += bool(detections)
                for item in detections:
                    assert item.class_name in config.detector.class_names.values()
                    assert 0 <= item.confidence <= 1
                    assert all(math.isfinite(v) for v in item.bbox_xyxy)
                    classes[item.class_name] += 1
                stream.write(
                    json.dumps(
                        {
                            "frame_id": packet.metadata.frame_id,
                            "detections": [item.model_dump(mode="json") for item in detections],
                        }
                    )
                    + "\n"
                )
                annotated = draw_detections(packet.image_bgr, detections)
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(args.output / "small-annotated.mp4"),
                        cv2.VideoWriter.fourcc(*"mp4v"),
                        reader.fps,
                        (packet.metadata.frame_width, packet.metadata.frame_height),
                    )
                    assert writer.isOpened()
                    report["source_fps"] = reader.fps
                writer.write(annotated)
                if packet.metadata.frame_id in (20, 50, 79):
                    cv2.imwrite(
                        str(args.output / f"small-frame-{packet.metadata.frame_id}.jpg"), annotated
                    )
                if len(durations) % 50 == 0:
                    print(f"Small frames: {len(durations)}", flush=True)
    finally:
        if writer is not None:
            writer.release()
    report["video_wall_seconds_including_decode_and_output"] = time.perf_counter() - start
    report["frames"] = len(durations)
    report["frames_with_detections"] = frames_with_detections
    report["detection_class_counts"] = dict(classes)
    report["inference_seconds"] = sum(durations)
    report["inference_fps"] = len(durations) / sum(durations)
    report["per_frame_seconds"] = durations
    report["memory"] = memory(torch)
    capture = cv2.VideoCapture(str(args.output / "small-annotated.mp4"))
    output_frames = 0
    while capture.read()[0]:
        output_frames += 1
    capture.release()
    report["annotated_video_decoded_frames"] = output_frames
    assert len(durations) == args.expected_frames == output_frames
    assert frames_with_detections > 0


def qwen_stage(torch: Any, args: argparse.Namespace, report: dict[str, Any]) -> None:
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from fallguard.semantic.providers.local_qwen import parse_provider_payload

    bundle = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidate = next(c for c in bundle["candidates"] if c["candidate_id"] == args.candidate_id)
    if candidate["subject_id"] == 4:
        raise ValueError("S4 is excluded from runtime smoke checks")
    image_refs = [
        candidate["images"][role]["person_crop"] for role in ("before", "during", "after")
    ]
    for ref in image_refs:
        assert sha256(ref["path"]) == ref["sha256"]
    report["candidate_id"] = candidate["candidate_id"]
    report["images"] = image_refs
    report["precision"] = args.precision
    report["attention"] = "eager"
    report["model_path"] = str(args.model.resolve())
    report["model_config_sha256"] = sha256(args.model / "config.json")
    manifest = json.loads((args.model / "download-manifest.json").read_text(encoding="utf-8"))
    report["model_revision"] = manifest["revision"]
    report["verified_model_files"] = []
    for entry in manifest["files"]:
        if entry["path"].endswith(".safetensors"):
            actual_hash = sha256(args.model / entry["path"])
            assert actual_hash == entry["sha256"]
            report["verified_model_files"].append({"path": entry["path"], "sha256": actual_hash})
    options: dict[str, Any] = {
        "dtype": torch.float16,
        "device_map": {"": 0},
        "attn_implementation": "eager",
        "local_files_only": True,
        "trust_remote_code": False,
    }
    start = time.perf_counter()
    processor_factory: Any = AutoProcessor
    processor = processor_factory.from_pretrained(
        args.model, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForMultimodalLM.from_pretrained(args.model, **options).eval()
    torch.cuda.synchronize()
    report["load_seconds"] = time.perf_counter() - start
    report["device_map"] = {
        k: str(v) for k, v in getattr(model, "hf_device_map", {"": model.device}).items()
    }
    report["parameter_devices"] = sorted({str(p.device) for p in model.parameters()})
    assert report["parameter_devices"] == ["cuda:0"]
    report["load_memory"] = memory(torch)
    print(f"Qwen loaded: {report['load_seconds']:.2f}s; {report['load_memory']}", flush=True)
    instruction = (
        "Return exactly one JSON object and no markdown or extra text. Use these exact "
        "fields and JSON types: decision is one of fall, not_fall, uncertain; confidence "
        "is a number from 0 to 1 or null; reason is a non-empty string; "
        "attempt_to_stand is true, false, or null; risk_level is one of low, medium, "
        "high, unknown; model_recommends_alert is true, false, or null."
    )
    context = json.dumps(
        {
            "task": (
                "Determine whether the same person undergoes an accidental fall across "
                "three chronological person crops: before, during, after. Distinguish "
                "ordinary sitting, bending, lying down intentionally, and camera artifacts."
            ),
            "image_order": ["before", "during", "after"],
            "temporal_candidate_start_seconds": candidate["event_start_seconds"],
            "semantic_output_language": "English",
        }
    )
    content = [{"type": "image", "path": str(Path(ref["path"]).resolve())} for ref in image_refs]
    content.append({"type": "text", "text": instruction + "\n" + context})
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    inputs = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )
    report["input_shapes"] = {k: list(v.shape) for k, v in inputs.items() if hasattr(v, "shape")}
    report["image_grid_thw"] = inputs["image_grid_thw"].tolist()
    assert len(report["image_grid_thw"]) == 3
    inputs = inputs.to(model.device)
    torch.cuda.synchronize()
    report["preprocess_seconds"] = time.perf_counter() - start
    print(f"Qwen generating: {report['input_shapes']}", flush=True)
    start = time.perf_counter()
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    torch.cuda.synchronize()
    report["generate_seconds"] = time.perf_counter() - start
    report["input_tokens"] = inputs["input_ids"].shape[1]
    report["output_tokens"] = generated.shape[1] - report["input_tokens"]
    decoded = processor.batch_decode(
        generated[:, report["input_tokens"] :], skip_special_tokens=True
    )[0]
    report["raw_output"] = decoded
    (args.output / f"qwen-{args.precision}-raw.txt").write_text(decoded, encoding="utf-8")
    report["assessment"] = parse_provider_payload(decoded).model_dump(mode="json")
    report["schema_valid"] = True
    report["memory"] = memory(torch)
    report["human_review_required"] = True
    print(decoded, flush=True)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cuda", "small", "qwen"])
    parser.add_argument("--output", type=Path, default=root / "artifacts/runtime-1080ti-20261018")
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=root
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
        / "Subject 1/ADL/01.mp4",
    )
    parser.add_argument("--expected-frames", type=int, default=245)
    parser.add_argument("--model", type=Path, default=root / "weights/vlm/Qwen3.5-4B")
    parser.add_argument(
        "--candidates",
        type=Path,
        default=root
        / "artifacts/semantic/gmdcsa24-recovery-v2-eventwise/semantic-candidate-manifest.json",
    )
    parser.add_argument("--candidate-id", default="subject-1/adl/01#event-1")
    parser.add_argument("--precision", choices=["fp16"], default="fp16")
    args = parser.parse_args()
    report_name = args.stage if args.stage != "qwen" else f"qwen-{args.precision}"
    if (args.output / f"{report_name}.json").exists():
        parser.error("report already exists; use a new --output directory to preserve evidence")
    os.chdir(root)
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(1080)
    name = args.stage if args.stage != "qwen" else f"qwen-{args.precision}"
    report: dict[str, Any] = {
        "stage": name,
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "arch_list": torch.cuda.get_arch_list(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": list(torch.cuda.get_device_capability()),
        "formal_benchmark": False,
    }
    torch.cuda.reset_peak_memory_stats()
    sampler = GPUSampler()
    sampler.thread.start()
    start = time.perf_counter()
    try:
        {"cuda": cuda_stage, "small": small_stage, "qwen": qwen_stage}[args.stage](
            torch, args, report
        )
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        report["failure_memory"] = memory(torch)
        traceback.print_exc()
    finally:
        report["stage_wall_seconds"] = time.perf_counter() - start
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        write_json(
            args.output / f"{name}-gpu-samples.json",
            {"samples": sampler.rows, "errors": sampler.errors},
        )
        report["device_sampled_peak_used_mib"] = max(
            (r["device_used_mib"] for r in sampler.rows), default=None
        )
        report["device_first_sample_used_mib"] = (
            sampler.rows[0]["device_used_mib"] if sampler.rows else None
        )
        write_json(args.output / f"{name}.json", report)
        print(
            json.dumps(
                {k: v for k, v in report.items() if k not in {"per_frame_seconds", "traceback"}},
                ensure_ascii=False,
            ),
            flush=True,
        )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
