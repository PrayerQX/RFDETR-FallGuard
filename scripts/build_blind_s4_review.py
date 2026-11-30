#!/usr/bin/env python3
"""Build a Subject 4 review page from source metadata, without draft labels or predictions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "data/processed/gmdcsa24/manifest.json"
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    source = sorted(
        (row for row in manifest["records"] if row["subject_id"] == 4),
        key=lambda row: row["video_id"],
    )
    if len(source) != 37 or len({row["video_id"] for row in source}) != 37:
        raise ValueError("Expected 37 distinct Subject 4 source videos")
    root = args.dataset_root.resolve()
    rows = []
    for number, row in enumerate(source, 1):
        video = (root / row["relative_path"]).resolve()
        if not video.is_relative_to(root) or not video.is_file():
            raise ValueError(f"Video unavailable: {row['video_id']}")
        rows.append(
            {
                "video_number": number,
                "video_id": row["video_id"],
                "video_url": video.as_uri(),
                "total_frames": row["frames"],
                "fps": row["fps"],
                "source_video_sha256": row["sha256"],
                "members": [],
            }
        )
    data = {
        "kind": "BLIND_S4_SOURCE_ONLY_REVIEW_DATA",
        "source_manifest_sha256": sha256(args.manifest),
        "contains_draft_labels": False,
        "contains_model_predictions": False,
        "rows": rows,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_path = args.output_dir / "review-data.json"
    data_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    html = (ROOT / "scripts/templates/blind_s4_review.html").read_text(encoding="utf-8")
    html = html.replace("PAYLOAD", payload).replace("DATA_SHA", sha256(data_path))
    (args.output_dir / "review.html").write_text(html, encoding="utf-8")
    print(f"Prepared blind source-only review for {len(rows)} videos: {args.output_dir}")


if __name__ == "__main__":
    main()
