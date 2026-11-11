#!/usr/bin/env python3
"""Rebuild selected candidate views as context-rich full frames for Qwen experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2

from fallguard.session import make_session_id
from fallguard.video import VideoReader, write_image

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video-id", action="append", default=[])
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--mode", choices=("full", "expanded"), default="full")
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory must be empty")
    original = json.loads(args.input.read_text(encoding="utf-8"))
    source_manifest = ROOT / "data/processed/gmdcsa24/manifest.json"
    manifest = json.loads(source_manifest.read_text(encoding="utf-8"))
    if original["source_manifest_sha256"] != sha(source_manifest):
        raise ValueError("Source manifest does not match candidate input")
    videos = {v["video_id"]: v for v in manifest["records"] if v["subject_id"] in (1, 2, 3)}
    candidates = [c for c in original["candidates"] if args.all or c["video_id"] in args.video_id]
    if not candidates or set(args.video_id) - {c["video_id"] for c in candidates}:
        raise ValueError("Selected videos must have at least one candidate")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    result = {k: v for k, v in original.items() if k not in ("candidates", "videos")}
    result.update(
        {
            "status": "running",
            "source_candidate_sha256": sha(args.input),
            "view_policy": args.mode + ": longest side <= 640px",
            "candidates": [],
        }
    )
    try:
        for video_id in sorted({c["video_id"] for c in candidates}):
            record = videos[video_id]
            path = (dataset / record["relative_path"]).resolve()
            if not path.is_relative_to(dataset.resolve()) or sha(path) != record["sha256"]:
                raise ValueError(f"Video hash mismatch: {video_id}")
            relevant = [c for c in candidates if c["video_id"] == video_id]
            wanted = {item["frame_id"] for c in relevant for item in c["images"].values()}
            saved = {}
            source_frames = {}
            with VideoReader(
                path, source_id=video_id, session_id=make_session_id("context-frame")
            ) as reader:
                for packet in reader.frames():
                    frame_id = packet.metadata.frame_id
                    if frame_id not in wanted:
                        continue
                    frame = packet.image_bgr
                    if args.mode == "expanded":
                        source_frames[frame_id] = frame
                        continue
                    h, w = frame.shape[:2]
                    ratio = min(1.0, 640 / max(h, w))
                    resized = (
                        cv2.resize(
                            frame,
                            (max(1, round(w * ratio)), max(1, round(h * ratio))),
                            interpolation=cv2.INTER_AREA,
                        )
                        if ratio < 1
                        else frame
                    )
                    target = (
                        output / "images" / video_id.replace("/", "__") / f"frame-{frame_id}.jpg"
                    )
                    digest = write_image(target, resized)
                    saved[frame_id] = {
                        "path": str(target),
                        "sha256": digest,
                        "kind": "full_frame",
                        "width": resized.shape[1],
                        "height": resized.shape[0],
                    }
            if set(source_frames if args.mode == "expanded" else saved) != wanted:
                raise ValueError(f"Could not decode every wanted frame for {video_id}")
            for candidate in relevant:
                row = dict(candidate)
                row["images"] = {}
                for role, view in candidate["images"].items():
                    if args.mode == "full":
                        row["images"][role] = {
                            **view,
                            "person_crop": None,
                            "full_frame": saved[view["frame_id"]],
                        }
                        continue
                    frame = source_frames[view["frame_id"]]
                    h, w = frame.shape[:2]
                    x1, y1, x2, y2 = view["bbox_xyxy"]
                    pad_x, pad_y = (x2 - x1) // 2, (y2 - y1) // 2
                    x1, x2 = max(0, x1 - pad_x), min(w, x2 + pad_x)
                    y1, y2 = max(0, y1 - pad_y), min(h, y2 + pad_y)
                    image = frame[y1:y2, x1:x2]
                    if not image.size:
                        raise ValueError(f"Empty expanded crop: {candidate['candidate_id']}")
                    ratio = min(1.0, 640 / max(image.shape[:2]))
                    if ratio < 1:
                        image = cv2.resize(
                            image,
                            (round(image.shape[1] * ratio), round(image.shape[0] * ratio)),
                            interpolation=cv2.INTER_AREA,
                        )
                    folder = output / "images" / candidate["candidate_id"].replace("/", "__")
                    target = folder / f"{role}-{view['frame_id']}.jpg"
                    digest = write_image(target, image)
                    image_ref = {
                        "path": str(target),
                        "sha256": digest,
                        "kind": "person_crop",
                        "width": image.shape[1],
                        "height": image.shape[0],
                    }
                    row["images"][role] = {**view, "person_crop": image_ref, "full_frame": None}
                result["candidates"].append(row)
            print(video_id, len(relevant), flush=True)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (output / "context-candidates.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
