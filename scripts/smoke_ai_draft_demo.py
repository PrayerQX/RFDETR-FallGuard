#!/usr/bin/env python3
"""Exercise the local Gradio callback on one ADL and one fall video on 1080 Ti."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from validate_1080ti import sha256, write_json


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-qwen", action="store_true")
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=root / "artifacts/ai-draft-full-1080ti-20261018",
    )
    args = parser.parse_args()
    output = args.bundle_root / (
        "demo-full-qwen-smoke.json" if args.with_qwen else "demo-smoke.json"
    )
    if output.exists():
        parser.error("smoke report already exists; choose a fresh --bundle-root")
    sys.path.insert(0, str(root))
    from app.gradio_app import build_app

    manifest_path = args.bundle_root / "draft-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_id = {row["video_id"]: row for row in manifest["records"]}
    targets = (
        ("subject-1/fall/01",) if args.with_qwen else ("subject-1/adl/01", "subject-1/fall/01")
    )
    dataset_root = (
        root
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    checkpoint = root / "checkpoints/small/checkpoint_best_total.pth"
    config = root / (
        "configs/runtime/1080ti-full.yaml"
        if args.with_qwen
        else "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    )
    provider = "local_qwen" if args.with_qwen else "none"
    app = build_app(str(config))
    process = app.fns[0].fn
    rows = []
    try:
        for video_id in targets:
            record = by_id[video_id]
            path = dataset_root / record["relative_path"]
            started = time.perf_counter()
            result, state = process(
                str(path),
                "Real offline video",
                provider,
                False,
                "small",
                str(checkpoint),
                None,
            )
            assert "error" not in result, result
            assert result["mode"] == "REAL" and state["runs"] == 1
            semantic_decisions = [
                alert["semantic_assessment"]["decision"]
                for alert in result["alerts"]
                if alert.get("semantic_assessment")
                and alert["semantic_assessment"]["provider"] == "local_qwen"
            ]
            if args.with_qwen:
                assert semantic_decisions, "UI produced no Qwen semantic assessment"
            rows.append(
                {
                    "video_id": video_id,
                    "draft_label": record["label"],
                    "video_sha256": sha256(path),
                    "mode": result["mode"],
                    "events": len(result["events"]),
                    "alert_decisions": len(result["alerts"]),
                    "alerts": sum(item["should_alert"] for item in result["alerts"]),
                    "qwen_semantic_decisions": semantic_decisions,
                    "wall_seconds": time.perf_counter() - started,
                }
            )
    finally:
        app.close()
    report = {
        "status": "passed",
        "formal_ground_truth": False,
        "ui_provider": provider,
        "qwen_full_cascade_checked_separately": not args.with_qwen,
        "config_sha256": sha256(config),
        "checkpoint_sha256": sha256(checkpoint),
        "rows": rows,
    }
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
