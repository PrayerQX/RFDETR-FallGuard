#!/usr/bin/env python3
"""Replay cached S1-S3 detections through the opt-in integrated motion recheck."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from fallguard.config import load_config
from fallguard.events.replay import candidate_from_event, replay_cached_video
from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--all-development", action="store_true")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    config_path = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    weights = ROOT / "checkpoints/small/checkpoint_best_total.pth"
    cache_dir = ROOT / "artifacts/full-rerun-1080ti-20261018/batch"
    report = json.loads((cache_dir / "report.json").read_text(encoding="utf-8"))
    for key, path in [
        ("manifest_sha256", manifest_path),
        ("config_sha256", config_path),
        ("checkpoint_sha256", weights),
    ]:
        if sha(path) != report[key]:
            raise ValueError(f"Historical cache provenance mismatch: {key}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {r["video_id"]: r for r in manifest["records"] if r["subject_id"] in (1, 2, 3)}
    ids = sorted(records if args.all_development else args.video_id)
    if not ids or set(ids) - records.keys():
        raise ValueError("Choose S1-S3 videos")
    caches = {r["video_id"]: ROOT / r["output"] for r in report["videos"]}
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    config = load_config(config_path)
    config.event.motion_recheck_enabled = True
    config.event.motion_recheck_threshold = 0.1
    config.semantic.provider = "none"
    config.semantic.fallback_providers = []
    config.benchmark.formal = False
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "status": "running",
        "formal_ground_truth": False,
        "selection_uses_labels": False,
        "source_manifest_sha256": sha(manifest_path),
        "source_cache_report_sha256": sha(cache_dir / "report.json"),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "effective_config": config.model_dump(mode="json"),
        "videos": [],
        "candidates": [],
    }
    dest = out / "motion-candidates.json"
    try:
        for index, video_id in enumerate(ids, 1):
            record = records[video_id]
            video = (dataset / record["relative_path"]).resolve()
            cache = caches[video_id].resolve()
            if (
                not video.is_relative_to(dataset.resolve())
                or sha(video) != record["sha256"]
                or not cache.is_relative_to(cache_dir.resolve())
            ):
                raise ValueError(f"Unexpected video or cache: {video_id}")
            events, frames = replay_cached_video(
                config, video, video_id, cache, out / "keyframes", expected_frames=record["frames"]
            )
            rechecks = [e for e in events if e.metadata.get("candidate_kind") == "motion_recheck"]
            for i, event in enumerate(rechecks, 1):
                c = candidate_from_event(event, record, i)
                c["candidate_id"] = f"{video_id}#motion-{i}"
                result["candidates"].append(c)
            result["videos"].append(
                {
                    "video_id": video_id,
                    "frames": frames,
                    "original_events": len(events) - len(rechecks),
                    "motion_rechecks": len(rechecks),
                    "cache_sha256": sha(cache),
                }
            )
            dest.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"{index}/{len(ids)} {video_id}: {len(rechecks)} rechecks", flush=True)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
