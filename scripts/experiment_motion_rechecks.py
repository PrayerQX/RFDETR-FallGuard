#!/usr/bin/env python3
"""Replay detector caches and test motion-triggered extra three-frame candidates.

Exploratory only: no human labels are read when selecting frames. Existing online
pipeline and historical experiment outputs are not modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from fallguard.config import load_config
from fallguard.events.replay import cached_detections
from fallguard.factory import build_pipeline
from fallguard.session import make_session_id
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.video import VideoReader, write_image

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--all-development", action="store_true")
    parser.add_argument("--motion-threshold", type=float, default=0.35)
    parser.add_argument("--cooldown-seconds", type=float, default=2.0)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output must be an empty directory")
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    config_path = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    weight_path = ROOT / "checkpoints/small/checkpoint_best_total.pth"
    cache_dir = ROOT / "artifacts/full-rerun-1080ti-20261018/batch"
    cache_report = json.loads((cache_dir / "report.json").read_text(encoding="utf-8"))
    for provenance_key, path in [
        ("manifest_sha256", manifest_path),
        ("config_sha256", config_path),
        ("checkpoint_sha256", weight_path),
    ]:
        if sha(path) != cache_report[provenance_key]:
            raise ValueError(f"{provenance_key} does not match detector cache report")
    records = {
        r["video_id"]: r
        for r in json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
        if r["subject_id"] in (1, 2, 3)
    }
    ids = sorted(records if args.all_development else args.video_id)
    if not ids or set(ids) - records.keys():
        raise ValueError("Select known S1-S3 videos")
    caches = {r["video_id"]: ROOT / r["output"] for r in cache_report["videos"]}
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = load_config(config_path)
    config.semantic.provider = "none"
    config.semantic.fallback_providers = []
    config.benchmark.formal = False
    bundle: dict[str, Any] = {
        "status": "running",
        "formal_ground_truth": False,
        "selection_uses_labels": False,
        "selection": {
            "motion_threshold": args.motion_threshold,
            "cooldown_seconds": args.cooldown_seconds,
            "before_seconds": 0.5,
            "after_seconds": 1.0,
            "peak_window_seconds": 0.5,
        },
        "source_cache_report_sha256": sha(cache_dir / "report.json"),
        "source_manifest_sha256": sha(manifest_path),
        "videos": [],
        "candidates": [],
    }
    dest = output / "motion-candidates.json"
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
                raise ValueError(f"Video or cache path/hash mismatch for {video_id}")
            pipeline = build_pipeline(
                config, with_real_frontend=False, keyframe_output_dir=output / "baseline-keyframes"
            )
            tracker = ByteTrackAdapter(config.tracking)
            pending: dict[tuple[str, str, int], float] = {}
            pending_event_context: dict[tuple[str, str, int], dict[str, bool]] = {}
            last_trigger: dict[tuple[str, str, int], float] = {}
            previous_above: dict[tuple[str, str, int], bool] = {}
            frames = 0
            produced: list[dict[str, Any]] = []
            try:
                with (
                    cache.open(encoding="utf-8") as stream,
                    VideoReader(
                        video, source_id=video_id, session_id=make_session_id("motion-experiment")
                    ) as reader,
                ):
                    for packet in reader.frames():
                        line = stream.readline()
                        if not line.strip():
                            raise ValueError(f"Cache ends early for {video_id}")
                        detections = cached_detections(json.loads(line), packet.metadata)
                        tracked = tracker.update(detections, packet.metadata)
                        pipeline.process_tracked(packet.image_bgr, packet.metadata, tracked)
                        buffered = pipeline.frame_buffer._frames[-1]
                        now = packet.metadata.timestamp_seconds
                        for key, score in buffered.motion_scores.items():
                            above = math.isfinite(score) and score >= args.motion_threshold
                            if (
                                above
                                and not previous_above.get(key, False)
                                and key not in pending
                                and now - last_trigger.get(key, -1e9) >= args.cooldown_seconds
                            ):
                                pending[key] = now
                                last_trigger[key] = now
                                active = [
                                    event
                                    for event in pipeline.event_manager.active_events()
                                    if (event.source_id, event.session_id, event.track_id) == key
                                ]
                                pending_event_context[key] = {
                                    "active_event": bool(active),
                                    "active_event_already_reviewed": any(
                                        event.event_id in pipeline._reviewed_event_ids
                                        for event in active
                                    ),
                                }
                            previous_above[key] = above
                        for key, trigger in list(pending.items()):
                            if now < trigger + 1.0:
                                continue
                            available = [
                                f for f in pipeline.frame_buffer._frames if key in f.person_bboxes
                            ]
                            before = [
                                f for f in available if f.metadata.timestamp_seconds < trigger
                            ]
                            middle = [
                                f
                                for f in available
                                if trigger <= f.metadata.timestamp_seconds <= trigger + 0.5
                            ]
                            after = [
                                f
                                for f in available
                                if f.metadata.timestamp_seconds >= trigger + 0.75
                            ]
                            if before and middle and after:
                                chosen = {
                                    "before": min(
                                        before,
                                        key=lambda f: abs(
                                            f.metadata.timestamp_seconds - (trigger - 0.5)
                                        ),
                                    ),
                                    "during": max(
                                        middle, key=lambda f: f.motion_scores.get(key, 0.0)
                                    ),
                                    "after": min(
                                        after,
                                        key=lambda f: abs(
                                            f.metadata.timestamp_seconds - (trigger + 1.0)
                                        ),
                                    ),
                                }
                                if len({f.metadata.frame_id for f in chosen.values()}) == 3:
                                    candidate_id = f"{video_id}#motion-{len(produced) + 1}"
                                    folder = (
                                        output
                                        / "images"
                                        / video_id.replace("/", "__")
                                        / f"motion-{len(produced) + 1}"
                                    )
                                    imgs: dict[str, Any] = {}
                                    for role, frame in chosen.items():
                                        x1, y1, x2, y2 = (
                                            round(v) for v in frame.person_bboxes[key]
                                        )
                                        h, w = frame.image_bgr.shape[:2]
                                        x1, x2, y1, y2 = (
                                            max(0, x1),
                                            min(w, x2),
                                            max(0, y1),
                                            min(h, y2),
                                        )
                                        if x2 <= x1 or y2 <= y1:
                                            imgs = {}
                                            break
                                        crop = frame.image_bgr[y1:y2, x1:x2]
                                        path = folder / f"{role}-{frame.metadata.frame_id}.jpg"
                                        digest = write_image(path, crop)
                                        imgs[role] = {
                                            "frame_id": frame.metadata.frame_id,
                                            "timestamp_seconds": frame.metadata.timestamp_seconds,
                                            "bbox_xyxy": [x1, y1, x2, y2],
                                            "person_crop": {
                                                "path": str(path),
                                                "sha256": digest,
                                                "kind": "person_crop",
                                                "width": x2 - x1,
                                                "height": y2 - y1,
                                            },
                                            "full_frame": None,
                                        }
                                    if len(imgs) == 3:
                                        produced.append(
                                            {
                                                "candidate_id": candidate_id,
                                                "video_id": video_id,
                                                "subject_id": record["subject_id"],
                                                "track_id": key[2],
                                                "trigger_seconds": trigger,
                                                "event_start_seconds": trigger,
                                                "trigger_context": pending_event_context[key],
                                                "images": imgs,
                                                "keyframe_person_binding": "source_session_track",
                                                "human_review_status": "pending",
                                            }
                                        )
                            del pending[key]
                            del pending_event_context[key]
                        frames += 1
                    if stream.read().strip() or frames != record["frames"]:
                        raise ValueError(f"Cache/video frame count mismatch for {video_id}")
                pipeline.finish()
            finally:
                pipeline.close()
            bundle["candidates"].extend(produced)
            bundle["videos"].append(
                {
                    "video_id": video_id,
                    "frames": frames,
                    "candidate_count": len(produced),
                    "cache_sha256": sha(cache),
                }
            )
            dest.write_text(
                json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(f"{index}/{len(ids)} {video_id}: {len(produced)} motion candidates", flush=True)
        bundle["status"] = "passed"
    except Exception as exc:
        bundle["status"] = "failed"
        bundle["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        dest.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
