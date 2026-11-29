#!/usr/bin/env python3
"""Inspect tracking observations behind unavailable endpoint estimates, without labels."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from fallguard.config import load_config
from fallguard.events.replay import cached_detections
from fallguard.schemas import TrackedDetection
from fallguard.session import make_session_id
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.video import VideoReader

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    diag_path = ROOT / "artifacts/endpoint-dedup-20261118/endpoint-diagnostic-current.json"
    online_path = ROOT / "artifacts/acceptance-20261028/context-online-all/online-report.json"
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    cache_report_path = ROOT / "artifacts/full-rerun-1080ti-20261018/batch/report.json"
    config_path = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    diag, online, manifest, cache_report = [
        json.loads(x.read_text(encoding="utf8"))
        for x in (diag_path, online_path, manifest_path, cache_report_path)
    ]
    if (
        online["status"] != "passed"
        or cache_report["status"] != "passed"
        or sha(online_path) != diag["source_sha256"][str(online_path.relative_to(ROOT))]
        or sha(manifest_path) != online["manifest_sha256"]
        or sha(config_path) != cache_report["config_sha256"]
    ):
        raise ValueError("Input provenance mismatch")
    wanted = {
        v["video_id"]: [e for e in v["episodes"] if e["status"] != "estimated"]
        for v in diag["rows"]
    }
    wanted = {k: v for k, v in wanted.items() if v}
    records = {r["video_id"]: r for r in manifest["records"] if r["subject_id"] in (1, 2, 3)}
    caches = {r["video_id"]: ROOT / r["output"] for r in cache_report["videos"]}
    online_by_id = {r["video_id"]: r for r in online["videos"]}
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    cfg = load_config(config_path)
    low = set(cfg.detector.posture_groups.get("fall", [])) | set(
        cfg.detector.posture_groups.get("lying", [])
    )
    rows = []
    for vid, groups in sorted(wanted.items()):
        record = records[vid]
        source = (dataset / record["relative_path"]).resolve()
        cache = caches[vid].resolve()
        if (
            not source.is_relative_to(dataset)
            or sha(source) != record["sha256"]
            or not cache.is_relative_to(cache_report_path.parent.resolve())
        ):
            raise ValueError("Unexpected source path or hash")
        parent_events = {e["event_id"]: e for e in online_by_id[vid]["events"]}
        observations = collections.defaultdict(list)
        tracker = ByteTrackAdapter(cfg.tracking)
        with (
            cache.open(encoding="utf8") as stream,
            VideoReader(
                source, source_id=vid, session_id=make_session_id("endpoint-evidence")
            ) as reader,
        ):
            for packet in reader.frames():
                line = stream.readline()
                if not line.strip():
                    raise ValueError("Cache ends early")
                for obs in tracker.update(
                    cached_detections(json.loads(line), packet.metadata), packet.metadata
                ):
                    observations[obs.track_id].append(obs)
            if stream.read().strip():
                raise ValueError("Cache has extra frames")
        for group in groups:
            parent = parent_events[group["episode_id"]]
            seq = [
                x
                for x in observations[group["track_id"]]
                if parent["start_frame"] <= x.frame_id <= parent["end_frame"]
            ]
            segments = []
            segment: list[TrackedDetection] = []
            for obs in seq:
                is_low = obs.class_name in low
                continuous = not segment or (
                    obs.frame_id == segment[-1].frame_id + 1
                    and obs.timestamp_seconds - segment[-1].timestamp_seconds
                    <= cfg.event.fall_end_max_observation_gap_seconds + 1e-9
                )
                if not is_low or not continuous:
                    if segment:
                        segments.append(segment)
                    segment = []
                if is_low:
                    segment.append(obs)
            if segment:
                segments.append(segment)
            duration = max(
                (s[-1].timestamp_seconds - s[0].timestamp_seconds for s in segments), default=0.0
            )
            max_drop = 0.0
            for seg in segments:
                low_y = float("inf")
                for obs in seg:
                    y = obs.center[1] / obs.frame_height
                    low_y = min(low_y, y)
                    max_drop = max(max_drop, y - low_y)
            rows.append(
                {
                    "video_id": vid,
                    "episode_id": group["episode_id"],
                    "track_id": group["track_id"],
                    "status": group["status"],
                    "parent_start_frame": parent["start_frame"],
                    "parent_end_frame": parent["end_frame"],
                    "tracked_observations": len(seq),
                    "low_posture_observations": sum(len(s) for s in segments),
                    "longest_continuous_low_seconds": duration,
                    "max_downward_in_low_segment": max_drop,
                    "cache_sha256": sha(cache),
                }
            )
        print(vid, len(groups), flush=True)
    result = {
        "status": "passed",
        "kind": "LABEL_BLIND_UNAVAILABLE_ENDPOINT_OBSERVATION_DIAGNOSTIC",
        "formal_accuracy": False,
        "note": (
            "Detection cache and tracker only; labels not read. Presence of observed downward "
            "movement or stable low posture does not establish a fall."
        ),
        "source_sha256": {
            str(x.relative_to(ROOT)): sha(x)
            for x in (diag_path, online_path, manifest_path, cache_report_path, config_path)
        },
        "low_postures": sorted(low),
        "rows": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                "groups": len(rows),
                "less_than_half_second_low": sum(
                    x["longest_continuous_low_seconds"] < 0.5 for x in rows
                ),
                "insufficient_downward": sum(x["max_downward_in_low_segment"] < 0.03 for x in rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
