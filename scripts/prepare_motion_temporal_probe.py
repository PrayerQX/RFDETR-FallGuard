#!/usr/bin/env python3
"""Prepare a label-blind five-view probe for distinguishing exercise from falls."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import pairwise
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
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--candidate-id", action="append", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--skip-boundary", action="store_true")
    args = p.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    bundle = json.loads(args.input.read_text(encoding="utf-8"))
    selected = {
        c["candidate_id"]: c
        for c in bundle["candidates"]
        if args.all or c["candidate_id"] in args.candidate_id
    }
    if not selected or (not args.all and set(selected) != set(args.candidate_id)):
        raise ValueError("Candidate not found")
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    if sha(manifest_path) != bundle["source_manifest_sha256"]:
        raise ValueError("Manifest hash mismatch")
    manifest = {
        v["video_id"]: v
        for v in json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
        if v["subject_id"] in (1, 2, 3)
    }
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {
        "status": "running",
        "formal_ground_truth": False,
        "selection_uses_labels": bool(bundle.get("selection_uses_labels", False)),
        "sample_scope": "Previously reviewed development cases, not an independent sample",
        "source_manifest_sha256": sha(manifest_path),
        "source_candidate_sha256": sha(args.input),
        "candidates": [],
        "skipped": [],
    }
    try:
        for cid, candidate in selected.items():
            vid = candidate["video_id"]
            record = manifest[vid]
            source = (dataset / record["relative_path"]).resolve()
            if not source.is_relative_to(dataset.resolve()) or sha(source) != record["sha256"]:
                raise ValueError(f"Invalid video: {vid}")
            views = [candidate["images"][role] for role in ("before", "during", "after")]
            for v in views:
                if sha(Path(v["person_crop"]["path"])) != v["person_crop"]["sha256"]:
                    raise ValueError(f"Image hash mismatch: {cid}")
            earlier = max(0, views[0]["frame_id"] - round(record["fps"] * 1.5))
            later = min(record["frames"] - 1, views[-1]["frame_id"] + round(record["fps"] * 1.5))
            if earlier >= views[0]["frame_id"] or later <= views[-1]["frame_id"]:
                if args.skip_boundary:
                    result["skipped"].append(
                        {
                            "candidate_id": cid,
                            "video_id": vid,
                            "reason": "insufficient additional frames at video boundary",
                        }
                    )
                    continue
                raise ValueError(f"Insufficient distinct context near video edge: {cid}")
            wanted = {earlier, later}
            saved = {}
            with VideoReader(
                source, source_id=vid, session_id=make_session_id("temporal-probe")
            ) as reader:
                for packet in reader.frames():
                    fid = packet.metadata.frame_id
                    if fid not in wanted:
                        continue
                    frame = packet.image_bgr
                    h, w = frame.shape[:2]
                    ratio = min(1, 320 / max(h, w))
                    if ratio < 1:
                        frame = cv2.resize(
                            frame,
                            (round(w * ratio), round(h * ratio)),
                            interpolation=cv2.INTER_AREA,
                        )
                    dest = out / "images" / cid.replace("/", "__") / f"context-{fid}.jpg"
                    digest = write_image(dest, frame)
                    saved[fid] = {
                        "frame_id": fid,
                        "timestamp_seconds": packet.metadata.timestamp_seconds,
                        "ref": {
                            "path": str(dest),
                            "sha256": digest,
                            "width": frame.shape[1],
                            "height": frame.shape[0],
                            "kind": "full_frame",
                        },
                    }
            if set(saved) != wanted:
                raise ValueError(f"Failed to decode context frames: {cid}")
            images = (
                [saved[earlier]]
                + [
                    {
                        "frame_id": v["frame_id"],
                        "timestamp_seconds": v["timestamp_seconds"],
                        "ref": v["person_crop"],
                    }
                    for v in views
                ]
                + [saved[later]]
            )
            if any(a["frame_id"] >= b["frame_id"] for a, b in pairwise(images)):
                raise ValueError(f"Insufficient distinct context near video edge: {cid}")
            result["candidates"].append(
                {
                    "candidate_id": cid,
                    "video_id": vid,
                    "track_id": candidate["track_id"],
                    "images": images,
                }
            )
            print(cid, [x["frame_id"] for x in images], flush=True)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (out / "probe-candidates.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
