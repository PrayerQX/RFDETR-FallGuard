#!/usr/bin/env python3
"""Explore surrounding scene frames for positive incomplete-view candidates on S1-S3."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2

from fallguard.session import make_session_id
from fallguard.video import VideoReader, write_image

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--video-id", action="append", default=[])
    p.add_argument("--all", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    online = json.loads(args.online_report.read_text(encoding="utf8"))
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    if online["status"] != "passed" or online["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Online report or manifest mismatch")
    manifest = {
        v["video_id"]: v
        for v in json.loads(manifest_path.read_text(encoding="utf8"))["records"]
        if v["subject_id"] in (1, 2, 3)
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "status": "running",
        "selection_uses_labels": False,
        "source_online_sha256": sha(args.online_report),
        "candidates": [],
        "skipped": [],
    }
    try:
        for video in online["videos"]:
            vid = video["video_id"]
            if not args.all and vid not in args.video_id:
                continue
            record = manifest[vid]
            source = (dataset / record["relative_path"]).resolve()
            if not source.is_relative_to(dataset) or sha(source) != record["sha256"]:
                raise ValueError(f"Video hash mismatch: {vid}")
            events = {e["event_id"]: e for e in video["events"]}
            for alert in video["alerts"]:
                event = events[alert["event_id"]]
                views = event["keyframes"]
                if not alert["should_alert"] or len(views) != 2:
                    continue
                refs = [v["person_crop"] or v["full_frame"] for v in views]
                if any(not ref or sha(Path(ref["path"])) != ref["sha256"] for ref in refs):
                    raise ValueError("Saved person frame hash mismatch")
                earlier = max(0, views[0]["frame_id"] - round(record["fps"] * 1.5))
                later = min(
                    record["frames"] - 1, views[-1]["frame_id"] + round(record["fps"] * 1.5)
                )
                cid = event["event_id"]
                if earlier >= views[0]["frame_id"] or later <= views[-1]["frame_id"]:
                    result["skipped"].append(
                        {
                            "candidate_id": cid,
                            "video_id": vid,
                            "reason": "context unavailable at video boundary",
                        }
                    )
                    continue
                saved = {}
                with VideoReader(
                    source, source_id=vid, session_id=make_session_id("incomplete-probe")
                ) as reader:
                    for packet in reader.frames():
                        fid = packet.metadata.frame_id
                        if fid not in (earlier, later):
                            continue
                        image = packet.image_bgr
                        h, w = image.shape[:2]
                        scale = min(1, 320 / max(h, w))
                        if scale < 1:
                            image = cv2.resize(
                                image,
                                (round(w * scale), round(h * scale)),
                                interpolation=cv2.INTER_AREA,
                            )
                        dest = out / "images" / cid / f"context-{fid}.jpg"
                        digest = write_image(dest, image)
                        saved[fid] = {
                            "frame_id": fid,
                            "timestamp_seconds": packet.metadata.timestamp_seconds,
                            "ref": {
                                "path": str(dest),
                                "sha256": digest,
                                "width": image.shape[1],
                                "height": image.shape[0],
                                "kind": "full_frame",
                            },
                        }
                if set(saved) != {earlier, later}:
                    raise ValueError("Could not decode scene context")
                images = (
                    [saved[earlier]]
                    + [
                        {
                            "frame_id": v["frame_id"],
                            "timestamp_seconds": v["timestamp_seconds"],
                            "ref": ref,
                        }
                        for v, ref in zip(views, refs, strict=True)
                    ]
                    + [saved[later]]
                )
                result["candidates"].append(
                    {
                        "candidate_id": cid,
                        "video_id": vid,
                        "track_id": event["track_id"],
                        "images": images,
                    }
                )
                print(vid, cid, [i["frame_id"] for i in images], flush=True)
        result["status"] = "passed"
    finally:
        (out / "probe-candidates.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )


if __name__ == "__main__":
    main()
