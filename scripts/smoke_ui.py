#!/usr/bin/env python3
"""Check the local Gradio API, keyframe gallery and report download without models."""

from __future__ import annotations

import argparse
import json
import socket
from pathlib import Path
from typing import Any

import httpx

from app.gradio_app import build_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/profiles/development.yaml")
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    if args.output_json.exists():
        parser.error("choose a new report path")
    from gradio_client import Client

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    app = build_app(args.config)
    report: dict[str, Any] = {"status": "running", "mode": "MOCK", "paid_api_call_performed": False}
    try:
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True)
        url = f"http://127.0.0.1:{port}"
        # ImageRef.path inside JSON is a business reference, not Gradio FileData.
        # Request actual downloadable FileData through the presentation endpoint instead.
        client = Client(url, verbose=False, download_files=False, analytics_enabled=False)
        result = client.predict(
            None, "MOCK engineering demo", "mock", False, "small", "", api_name="/process"
        )
        gallery, download = client.predict(result, api_name="/present_result")
        response = httpx.get(download["url"], timeout=10)
        response.raise_for_status()
        exported = response.json()
        if exported["events"] != result["events"] or not gallery:
            raise ValueError("download/gallery does not match the completed run")
        for view in gallery:
            response = httpx.get(view["image"]["url"], timeout=10)
            response.raise_for_status()
            if not response.headers.get("content-type", "").startswith("image/"):
                raise ValueError("gallery image is not served as an image")
        report.update(
            status="passed",
            gallery_images=len(gallery),
            report_download_http=200,
            events=len(exported["events"]),
            result_json=result["result_json"],
        )
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        app.close()
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
