#!/usr/bin/env python3
"""Record detector, tracker and temporal video decisions on the signed S1-S3 scope."""

from __future__ import annotations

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
LABELS = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
MANIFEST = ROOT / "data/processed/gmdcsa24/manifest.json"
DATA = (
    ROOT
    / "data/raw/gmdcsa24/extracted"
    / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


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
        raise ValueError("Output directory must be new and empty")
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from fallguard.config import AppConfig
    from fallguard.detection.rfdetr_adapter import RFDETRDetector
    from fallguard.factory import build_pipeline
    from fallguard.implementation_fingerprint import execution_fingerprint, runtime_core_sha256
    from fallguard.session import make_session_id
    from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
    from fallguard.video import VideoReader

    torch.set_num_threads(4)
    freeze = read(BASE / "freeze-current-development-pipeline.json")
    release = read(LABELS / "release-approved.json")
    manifest = read(MANIFEST)
    effective = BASE / "effective-config-candidate.json"
    if sha256(effective) != freeze["source_sha256"]["effective_config_candidate"]:
        raise ValueError("Effective config changed since freeze")
    if sha256(MANIFEST) != freeze["source_sha256"]["manifest"]:
        raise ValueError("Development manifest changed since freeze")
    if sha256(LABELS / "release-approved.json") != freeze["source_sha256"]["amended_label_release"]:
        raise ValueError("Signed label release changed since freeze")
    if runtime_core_sha256(ROOT) != freeze["runtime_core_sha256"]:
        raise ValueError("Runtime core changed since freeze")
    records = {item["video_id"]: item for item in manifest["records"]}
    all_ids = release["included_video_ids"]
    if len(all_ids) != 76 or len(set(all_ids)) != 76 or any(vid not in records for vid in all_ids):
        raise ValueError("Expected exactly 76 signed development videos")
    ids = all_ids[: args.max_videos]
    config = AppConfig.model_validate(read(effective))
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output.resolve()
    report: dict[str, Any] = {
        "status": "running",
        "scope": "signed S1-S3 76-video development comparison",
        "rules": {
            "detector_only": "any fallen detection in the full video",
            "detector_tracking": "any fallen tracked detection in the full video",
            "temporal": "any lifecycle fall event in the full video; no Qwen or motion recheck",
            "full": "from the frozen current-code online report; any should_alert=true",
        },
        "effective_config_sha256": sha256(effective),
        "manifest_sha256": sha256(MANIFEST),
        "release_sha256": sha256(LABELS / "release-approved.json"),
        "runtime_core_sha256": runtime_core_sha256(ROOT),
        "runner_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "expected_videos": len(ids),
        "videos": [],
    }
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    detector = None
    try:
        detector = RFDETRDetector(config.detector, device="cuda")
        detector.load()
        for index, vid in enumerate(ids, start=1):
            source = (DATA / records[vid]["relative_path"]).resolve()
            if (
                not source.is_relative_to(DATA.resolve())
                or sha256(source) != records[vid]["sha256"]
            ):
                raise ValueError(f"Source video hash mismatch: {vid}")
            pipeline = build_pipeline(config, with_real_frontend=False, ablation_mode="temporal")
            pipeline.detector = detector
            pipeline.tracker = ByteTrackAdapter(config.tracking)
            frames = fallen_detections = fallen_tracked = 0
            video_started = time.perf_counter()
            try:
                with VideoReader(
                    source, source_id=vid, session_id=make_session_id("ablation")
                ) as reader:
                    for packet in reader.frames():
                        result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                        frames += 1
                        fallen_detections += sum(
                            item.class_name == "fallen" for item in result.detections
                        )
                        fallen_tracked += sum(
                            item.class_name == "fallen" for item in result.tracked_detections
                        )
                pipeline.finish()
                events = pipeline.all_events()
                if frames != records[vid]["frames"]:
                    raise ValueError(f"Decoded frame count mismatch: {vid}")
                report["videos"].append(
                    {
                        "video_id": vid,
                        "status": "passed",
                        "frames": frames,
                        "wall_seconds": time.perf_counter() - video_started,
                        "fallen_detection_count": fallen_detections,
                        "fallen_tracked_count": fallen_tracked,
                        "temporal_event_count": len(events),
                        "temporal_events": [event.model_dump(mode="json") for event in events],
                        "decisions": {
                            "detector_only": fallen_detections > 0,
                            "detector_tracking": fallen_tracked > 0,
                            "temporal": bool(events),
                        },
                    }
                )
                write_json(out / "online-report.json", report)
                print(f"{index}/{len(ids)} {vid}", flush=True)
            finally:
                pipeline.detector = None
                pipeline.close()
        report["status"] = "passed" if args.max_videos == 76 else "smoke_passed"
    except KeyboardInterrupt:
        report["status"] = "interrupted"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        report["traceback"] = traceback.format_exc()
    finally:
        if detector is not None:
            detector.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (sample["device_used_mib"] for sample in sampler.rows), default=None
        )
        report["cuda_memory"] = memory(torch)
        write_json(out / "online-report.json", report)
        write_json(out / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors})
    return 0 if report["status"] in {"passed", "smoke_passed"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
