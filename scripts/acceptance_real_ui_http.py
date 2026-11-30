#!/usr/bin/env python3
"""Exercise a reviewed clip through local Gradio HTTP with real models."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import time
from pathlib import Path

import httpx
from validate_1080ti import GPUSampler, write_json

from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video-id", default="subject-2/fall/08")
    parser.add_argument(
        "--output", type=Path, default=Path("artifacts/acceptance-20261028/real-ui-http")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/runtime/1080ti-motion-context-experiment.yaml"),
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"),
    )
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from gradio_client import Client, handle_file

    from app.gradio_app import build_app

    torch.set_num_threads(4)
    target = args.output.resolve()
    if target.exists() and any(target.iterdir()):
        raise ValueError("Choose a fresh output location")
    target.mkdir(parents=True, exist_ok=True)
    config = args.config.resolve()
    manifest_file = ROOT / "data/processed/gmdcsa24/manifest.json"
    record = next(
        r
        for r in json.loads(manifest_file.read_text(encoding="utf8"))["records"]
        if r["video_id"] == args.video_id and r["subject_id"] in (1, 2, 3)
    )
    labels_file = args.labels.resolve()
    label = next(
        json.loads(s)
        for s in labels_file.read_text(encoding="utf8").splitlines()
        if json.loads(s)["video_id"] == record["video_id"]
    )
    if label["review_status"] != "reviewed" or label["video_decision"] not in ("fall", "not_fall"):
        raise ValueError("A reviewed video-level label is required")
    expected = label["video_decision"] == "fall"
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    video = (dataset / record["relative_path"]).resolve()
    if not video.is_relative_to(dataset) or sha(video) != record["sha256"]:
        raise ValueError("Source video changed")
    report = {
        "status": "running",
        "kind": "HTTP_REAL_MODEL",
        "video_id": record["video_id"],
        "expected_alert": expected,
        "source_sha256": record["sha256"],
        "config_sha256": sha(config),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "ui_source_sha256": sha(ROOT / "app/gradio_app.py"),
        "formal_accuracy": False,
    }
    started = time.perf_counter()
    sampler = GPUSampler()
    sampler.thread.start()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    app = build_app(str(config))
    try:
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
        client = Client(
            f"http://127.0.0.1:{port}", verbose=False, download_files=False, analytics_enabled=False
        )
        output = client.predict(
            handle_file(str(video)),
            "Real offline video",
            "local_qwen",
            False,
            "small",
            "",
            api_name="/process",
        )
        if (
            "error" in output
            or output.get("frames") != record["frames"]
            or output.get("input_video", {}).get("sha256") != record["sha256"]
        ):
            raise ValueError(
                f"HTTP model processing or source identity failed: {output.get('error')}"
            )
        gallery, download = client.predict(output, api_name="/present_result")
        response = httpx.get(download["url"], timeout=10)
        response.raise_for_status()
        exported = response.json()
        if (
            exported["events"] != output["events"]
            or exported["input_video"]["sha256"] != record["sha256"]
        ):
            raise ValueError("Downloaded report differs from processed source")
        if not gallery:
            raise ValueError("No event images returned")
        for view in gallery:
            response = httpx.get(view["image"]["url"], timeout=10)
            response.raise_for_status()
            if not response.headers.get("content-type", "").startswith("image/"):
                raise ValueError("Gallery image not served as image")
        detected = any(a["should_alert"] for a in output["alerts"])
        report.update(
            status="passed" if detected == expected else "outcome_mismatch",
            frames=output["frames"],
            gallery_images=len(gallery),
            alert=detected,
            events=len(output["events"]),
            report_download_http=200,
            result_json=output["result_json"],
        )
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        app.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["source_unchanged"] = (
            report["execution_fingerprint"] == execution_fingerprint(ROOT, Path(__file__))
            and report["ui_source_sha256"] == sha(ROOT / "app/gradio_app.py")
            and report["config_sha256"] == sha(config)
        )
        if not report["source_unchanged"]:
            report.update(
                status="failed", error="Implementation or config changed during validation"
            )
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (x["device_used_mib"] for x in sampler.rows), default=None
        )
        write_json(target / "report.json", report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
