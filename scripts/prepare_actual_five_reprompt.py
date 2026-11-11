#!/usr/bin/env python3
"""Reconstruct the exact five images and timestamps from a completed online run."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path
from typing import Any

from fallguard.session import make_session_id
from fallguard.video import VideoReader

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    run = json.loads(a.online_report.read_text(encoding="utf8"))
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    if run["status"] != "passed" or run["manifest_sha256"] != sha(manifest_path):
        raise ValueError("Run or manifest mismatch")
    manifest = {
        x["video_id"]: x
        for x in json.loads(manifest_path.read_text(encoding="utf8"))["records"]
        if x["subject_id"] in (1, 2, 3)
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    ).resolve()
    result: dict[str, Any] = {
        "status": "running",
        "formal_ground_truth": False,
        "selection_uses_labels": False,
        "note": (
            "All online verified five-view candidates; prompt was chosen using development labels."
        ),
        "source_online_sha256": sha(a.online_report),
        "candidates": [],
    }
    for v in run["videos"]:
        vid = v["video_id"]
        source = (dataset / manifest[vid]["relative_path"]).resolve()
        selected = [
            e
            for e in v["events"]
            if e["metadata"].get("five_view_status") == "verified"
            and e["metadata"].get("context_view_count") == 5
        ]
        if not selected:
            continue
        if not source.is_relative_to(dataset) or sha(source) != manifest[vid]["sha256"]:
            raise ValueError(f"Video hash mismatch: {vid}")
        contexts = {}
        wanted = set()
        for event in selected:
            meta = event["metadata"]
            for role in ("before", "after"):
                path = Path(meta[f"five_view_{role}_path"]).resolve()
                if sha(path) != meta[f"five_view_{role}_sha256"]:
                    raise ValueError("Context image hash mismatch")
                frame = int(path.stem.rsplit("-", 1)[-1])
                wanted.add(frame)
                contexts[(event["event_id"], role)] = (path, frame)
        timestamps = {}
        with VideoReader(source, source_id=vid, session_id=make_session_id("reprompt")) as reader:
            for packet in reader.frames():
                if packet.metadata.frame_id in wanted:
                    timestamps[packet.metadata.frame_id] = packet.metadata.timestamp_seconds
        if set(timestamps) != wanted:
            raise ValueError("Context source frames missing")
        for event in selected:
            meta = event["metadata"]
            scene = []
            for role in ("before", "after"):
                path, frame = contexts[(event["event_id"], role)]
                import cv2

                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError("Context image decode failed")
                scene.append(
                    {
                        "frame_id": frame,
                        "timestamp_seconds": timestamps[frame],
                        "ref": {
                            "path": str(path),
                            "sha256": meta[f"five_view_{role}_sha256"],
                            "width": image.shape[1],
                            "height": image.shape[0],
                            "kind": "full_frame",
                        },
                    }
                )
            middle = []
            for view in sorted(event["keyframes"], key=lambda x: x["timestamp_seconds"]):
                ref = view["person_crop"] or view["full_frame"]
                if not ref or sha(Path(ref["path"])) != ref["sha256"]:
                    raise ValueError("Person image hash mismatch")
                middle.append(
                    {
                        "frame_id": view["frame_id"],
                        "timestamp_seconds": view["timestamp_seconds"],
                        "ref": ref,
                    }
                )
            images = [scene[0], *middle, scene[1]]
            if len(images) != 5 or any(
                x["frame_id"] >= y["frame_id"] or x["timestamp_seconds"] >= y["timestamp_seconds"]
                for x, y in pairwise(images)
            ):
                raise ValueError("Invalid five-view ordering")
            result["candidates"].append(
                {
                    "candidate_id": event["event_id"],
                    "video_id": vid,
                    "track_id": event["track_id"],
                    "images": images,
                }
            )
    result["status"] = "passed"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print("verified candidates", len(result["candidates"]))


if __name__ == "__main__":
    main()
