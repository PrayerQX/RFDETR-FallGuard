#!/usr/bin/env python3
"""Rebuild S1-S3 keyframes with current online tracking and event rules."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from fallguard.config import load_config
from fallguard.events.replay import candidate_from_event, replay_cached_video
from fallguard.implementation_fingerprint import execution_fingerprint


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", type=Path, default=[])
    parser.add_argument("--all-development", action="store_true")
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--cache-report", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--offset-seconds", type=float, default=1.0)
    args = parser.parse_args()
    if args.offset_seconds <= 0:
        parser.error("--offset-seconds must be positive")
    if not (args.all_development or args.report or args.video_id):
        parser.error("select --all-development, --video-id, or --report")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("choose a new empty output directory; historical bundles are preserved")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = {str(record["video_id"]): record for record in manifest["records"]}
    selected = set(args.video_id)
    if args.all_development:
        selected.update(k for k, v in records.items() if v["subject_id"] in (1, 2, 3))
    for path in args.report:
        report = json.loads(path.read_text(encoding="utf-8"))
        selected.update(
            str(row["video_id"]) for row in report.get("rows", []) if row.get("predicted_fall")
        )
    if not selected or selected - records.keys():
        parser.error("selected videos are empty or missing from manifest")
    if any(records[key]["subject_id"] not in (1, 2, 3) for key in selected):
        parser.error("this engineering workflow only permits S1-S3; S4 stays locked")
    cache_report = json.loads(args.cache_report.read_text(encoding="utf-8"))
    expected_hashes = {
        "manifest_sha256": file_sha256(args.manifest),
        "config_sha256": file_sha256(args.config),
        "checkpoint_sha256": file_sha256(args.weights),
    }
    if cache_report.get("status") != "passed" or any(
        cache_report.get(k) != v for k, v in expected_hashes.items()
    ):
        parser.error("cache report does not match the manifest, detector config, or checkpoint")
    cached = {row["video_id"]: row for row in cache_report["videos"]}
    if selected - cached.keys() or any(cached[key]["status"] != "passed" for key in selected):
        parser.error("selected videos need complete passed detector caches")
    config = load_config(args.config)
    config.event.before_offset_seconds = args.offset_seconds
    config.event.after_offset_seconds = args.offset_seconds
    config.semantic.provider = "none"
    config.semantic.fallback_providers = []
    config.semantic.allow_fallback = False
    config.benchmark.formal = False
    args.output_dir.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "manifest_kind": "SEMANTIC_CANDIDATE_BUNDLE",
        "status": "running",
        "formal_ground_truth": False,
        "formal_accuracy": False,
        "human_confirmation_required_before_qlora_or_formal_claim": True,
        "execution_fingerprint": execution_fingerprint(root, Path(__file__)),
        "source_report_sha256": [file_sha256(path) for path in args.report],
        "source_manifest_sha256": expected_hashes["manifest_sha256"],
        "weights_sha256": expected_hashes["checkpoint_sha256"],
        "source_cache_report_sha256": file_sha256(args.cache_report),
        "source_cache_execution_fingerprint": cache_report.get("execution_fingerprint"),
        "cache_provenance_limit": (
            "legacy caches lack original per-file hashes; current hashes recorded, "
            "not retroactively certified"
        ),
        "effective_config": config.model_dump(mode="json"),
        "candidate_count": 0,
        "videos_expected": len(selected),
        "videos": [],
        "candidates": [],
    }
    output = args.output_dir / "semantic-candidate-manifest.json"
    try:
        for video_id in sorted(selected):
            record = records[video_id]
            video = (args.dataset_root / record["relative_path"]).resolve()
            if (
                not video.is_relative_to(args.dataset_root.resolve())
                or file_sha256(video) != record["sha256"]
            ):
                raise ValueError(f"source video path/hash mismatch: {video_id}")
            cache = (root / cached[video_id]["output"]).resolve()
            if not cache.is_relative_to(args.cache_report.parent.resolve()):
                raise ValueError(f"cache outside source batch directory: {video_id}")
            events, frames = replay_cached_video(
                config,
                video,
                video_id,
                cache,
                args.output_dir.resolve() / "keyframes",
                expected_frames=int(record["frames"]),
            )
            candidates = [
                candidate_from_event(event, record, index) for index, event in enumerate(events, 1)
            ]
            bundle["candidates"].extend(candidates)
            bundle["candidate_count"] = len(bundle["candidates"])
            bundle["videos"].append(
                {
                    "video_id": video_id,
                    "status": "passed",
                    "frames": frames,
                    "candidate_count": len(candidates),
                    "video_sha256": record["sha256"],
                    "cache_sha256": file_sha256(cache),
                    "cache": str(cache),
                }
            )
            output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
            print(
                f"{len(bundle['videos'])}/{len(selected)} {video_id}: {len(candidates)} candidates",
                flush=True,
            )
        bundle["status"] = "passed"
    except Exception as exc:
        bundle["status"] = "failed"
        bundle["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        output.write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"manifest": str(output), "candidate_count": bundle["candidate_count"]}))


if __name__ == "__main__":
    main()
