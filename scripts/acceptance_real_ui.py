#!/usr/bin/env python3
"""Exercise the Gradio callback with real local models on three reviewed clips."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

from validate_1080ti import GPUSampler, write_json

from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/runtime/1080ti-motion-context-experiment.yaml")
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from app.gradio_app import build_app, present_result

    torch.set_num_threads(4)
    target = args.output.resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError("Choose a fresh output location")
    target.mkdir(parents=True, exist_ok=True)
    config = args.config.resolve()
    manifest_file = ROOT / "data/processed/gmdcsa24/manifest.json"
    records = {
        v["video_id"]: v
        for v in json.loads(manifest_file.read_text(encoding="utf8"))["records"]
        if v["subject_id"] in (1, 2, 3)
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    result: dict[str, Any] = {
        "status": "running",
        "kind": "UI_CALLBACK_REAL_MODEL",
        "config_sha256": sha(config),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "ui_source_sha256": sha(ROOT / "app/gradio_app.py"),
        "formal_accuracy": False,
        "cases": [],
    }
    started = time.perf_counter()
    sampler = GPUSampler()
    sampler.thread.start()
    app = build_app(str(config))
    try:
        callback = app.fns[0].fn
        missing, state = callback(
            None, "Real offline video", "local_qwen", False, "small", "", None
        )
        if "error" not in missing:
            raise ValueError("Missing-video case was not rejected")
        result["missing_video_error"] = missing["error"]
        for vid, expected in [
            ("subject-2/adl/05", False),
            ("subject-2/adl/22", False),
            ("subject-2/fall/08", True),
        ]:
            record = records[vid]
            video = (dataset / record["relative_path"]).resolve()
            if not video.is_relative_to(dataset) or sha(video) != record["sha256"]:
                raise ValueError("Source video changed")
            start = time.perf_counter()
            output, state = callback(
                str(video), "Real offline video", "local_qwen", False, "small", "", state
            )
            images, report_path = present_result(output)
            if (
                "error" in output
                or output.get("frames") != record["frames"]
                or output.get("input_video", {}).get("sha256") != record["sha256"]
                or not report_path
                or not Path(report_path).is_file()
            ):
                raise ValueError(f"UI processing/export failed: {vid}: {output.get('error')}")
            actual = any(a["should_alert"] for a in output["alerts"])
            result["cases"].append(
                {
                    "video_id": vid,
                    "expected_alert": expected,
                    "actual_alert": actual,
                    "frames": output["frames"],
                    "events": len(output["events"]),
                    "alerts": len(output["alerts"]),
                    "gallery_images": len(images),
                    "gallery_captions": [caption for _, caption in images],
                    "export_path": report_path,
                    "export_sha256": sha(Path(report_path)),
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            print(vid, "alert", actual, "gallery", len(images), flush=True)
            write_json(target / "report.json", result)
        result["status"] = (
            "passed"
            if all(c["expected_alert"] == c["actual_alert"] for c in result["cases"])
            else "outcome_mismatch"
        )
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        app.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        result["source_unchanged"] = (
            result["execution_fingerprint"] == execution_fingerprint(ROOT, Path(__file__))
            and result["ui_source_sha256"] == sha(ROOT / "app/gradio_app.py")
            and result["config_sha256"] == sha(config)
        )
        if not result["source_unchanged"]:
            result.update(
                status="failed", error="Implementation or config changed during validation"
            )
        result["wall_seconds"] = time.perf_counter() - started
        result["device_sampled_peak_used_mib"] = max(
            (x["device_used_mib"] for x in sampler.rows), default=None
        )
        write_json(target / "report.json", result)
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
