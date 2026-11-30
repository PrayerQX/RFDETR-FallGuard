"""Record CAUCAFall v4 public AVI metadata without downloading media."""

from __future__ import annotations

import argparse
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

DATASET_ID = "7w7fccy7ky"
VERSION = 4
API = f"https://data.mendeley.com/public-api/datasets/{DATASET_ID}"
HEADERS = {
    "Accept": "application/vnd.mendeley-public-dataset.1+json",
    "User-Agent": "Mozilla/5.0 (compatible; RFDETR-FallGuard metadata audit)",
}


def get_json(url: str) -> list[dict[str, Any]]:
    request = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(request, timeout=45) as response:
        result = json.load(response)
    if not isinstance(result, list):
        raise ValueError(f"Expected list from {url}: {result!r}")
    return result


def folder_files(folder_id: str) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    start = 0
    while True:
        query = urllib.parse.urlencode(
            {"folder_id": folder_id, "version": VERSION, "$start": start, "$limit": 1000}
        )
        batch = get_json(f"{API}/files?{query}")
        results.extend(batch)
        if len(batch) < 1000:
            return results
        start += len(batch)


def build_manifest() -> dict[str, Any]:
    folders = get_json(f"{API}/folders/{VERSION}")
    by_id = {folder["id"]: folder for folder in folders}
    parents = {folder["parent_id"] for folder in folders if folder.get("parent_id")}
    leaves = [folder for folder in folders if folder["id"] not in parents]
    if len(leaves) != 100:
        raise ValueError(f"Expected 100 activity folders, got {len(leaves)}")

    videos = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        pending = {pool.submit(folder_files, folder["id"]): folder for folder in leaves}
        for future in as_completed(pending):
            folder = pending[future]
            parent = by_id[folder["parent_id"]]
            if by_id[parent["parent_id"]]["name"] != "CAUCAFall":
                raise ValueError(f"Unexpected folder ancestry: {folder!r}")
            avi = [file for file in future.result() if file["filename"].lower().endswith(".avi")]
            if len(avi) != 1:
                raise ValueError(
                    f"Expected one AVI in {parent['name']}/{folder['name']}, got {len(avi)}"
                )
            file = avi[0]
            details = file["content_details"]
            label = "fall" if folder["name"].lower().startswith("fall") else "adl"
            videos.append(
                {
                    "subject": parent["name"],
                    "activity": folder["name"],
                    "video_label": label,
                    "filename": file["filename"],
                    "file_id": file["id"],
                    "size_bytes": details["size"],
                    "sha256": details["sha256_hash"],
                    "download_url": details["download_url"],
                }
            )
    videos.sort(key=lambda item: (item["subject"], item["activity"], item["filename"]))
    counts = {
        label: sum(video["video_label"] == label for video in videos) for label in ("fall", "adl")
    }
    if len(videos) != 100 or counts != {"fall": 50, "adl": 50}:
        raise ValueError(f"Unexpected video counts: {len(videos)}, {counts}")
    if len({video["file_id"] for video in videos}) != 100:
        raise ValueError("Duplicate public file IDs")
    return {
        "kind": "CAUCAFALL_V4_PUBLIC_AVI_METADATA",
        "recorded_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "source": f"https://data.mendeley.com/datasets/{DATASET_ID}/{VERSION}",
        "dataset_id": DATASET_ID,
        "version": VERSION,
        "media_downloaded": False,
        "media_opened": False,
        "model_run": False,
        "video_count": len(videos),
        "label_counts": counts,
        "total_avi_bytes": sum(video["size_bytes"] for video in videos),
        "videos": videos,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Recorded {manifest['video_count']} AVI files, {manifest['total_avi_bytes']} bytes")


if __name__ == "__main__":
    main()
