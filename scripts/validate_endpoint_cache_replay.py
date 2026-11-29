#!/usr/bin/env python3
"""Explore causal endpoint estimates by replaying checked historical detector caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from fallguard.config import load_config
from fallguard.events.replay import replay_cached_video
from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--all-development", action="store_true")
    p.add_argument("--video-id", action="append", default=[])
    a = p.parse_args()
    if a.output.exists() and any(a.output.iterdir()):
        raise ValueError("Choose a new output folder")
    mp = ROOT / "data/processed/gmdcsa24/manifest.json"
    cp = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    weights = ROOT / "checkpoints/small/checkpoint_best_total.pth"
    cache_dir = ROOT / "artifacts/full-rerun-1080ti-20261018/batch"
    rp = cache_dir / "report.json"
    old = json.loads(rp.read_text(encoding="utf8"))
    if old["status"] != "passed" or any(
        old[k] != sha(path)
        for k, path in [
            ("manifest_sha256", mp),
            ("config_sha256", cp),
            ("checkpoint_sha256", weights),
        ]
    ):
        raise ValueError("Cache report provenance mismatch")
    records = {
        v["video_id"]: v
        for v in json.loads(mp.read_text(encoding="utf8"))["records"]
        if v["subject_id"] in (1, 2, 3)
    }
    ids = sorted(records if a.all_development else a.video_id)
    if not ids or set(ids) - set(records):
        raise ValueError("Select S1-S3 videos")
    caches = {v["video_id"]: ROOT / v["output"] for v in old["videos"] if v["status"] == "passed"}
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    cfg = load_config(cp)
    cfg.semantic.provider = "none"
    cfg.semantic.fallback_providers = []
    cfg.event.motion_recheck_enabled = False
    cfg.event.fall_end_estimation_enabled = True
    cfg.benchmark.formal = False
    a.output.mkdir(parents=True, exist_ok=True)
    dest = a.output / "report.json"
    result: dict[str, Any] = {
        "status": "running",
        "kind": "DETECTION_CACHE_ENDPOINT_REPLAY",
        "formal_accuracy": False,
        "note": (
            "Historical detector caches and newly replayed tracker; no Qwen and no new GPU "
            "inference. Cache frame metadata is validated; per-cache hashes are recorded "
            "at replay time."
        ),
        "manifest_sha256": sha(mp),
        "source_cache_report_sha256": sha(rp),
        "checkpoint_sha256": sha(weights),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "effective_config": cfg.model_dump(mode="json"),
        "videos": [],
    }
    started = time.perf_counter()
    try:
        for vid in ids:
            r = records[vid]
            source = (dataset / r["relative_path"]).resolve()
            cache = caches[vid].resolve()
            if (
                not source.is_relative_to(dataset)
                or sha(source) != r["sha256"]
                or not cache.is_relative_to(cache_dir.resolve())
            ):
                raise ValueError(f"Invalid video or cache: {vid}")
            events, frames = replay_cached_video(
                cfg, source, vid, cache, a.output / "keyframes", expected_frames=r["frames"]
            )
            result["videos"].append(
                {
                    "video_id": vid,
                    "frames": frames,
                    "cache_sha256": sha(cache),
                    "events": [e.model_dump(mode="json") for e in events],
                }
            )
            dest.write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
            print(len(result["videos"]), len(ids), vid, flush=True)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["wall_seconds"] = time.perf_counter() - started
        dest.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
