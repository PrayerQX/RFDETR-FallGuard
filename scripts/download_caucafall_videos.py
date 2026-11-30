"""Download exactly the frozen CAUCAFall AVI manifest and verify every file."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests


def safe_name(value: str) -> str:
    if value in {"", ".", ".."} or any(char in value for char in "/\\:"):
        raise ValueError(f"Unsafe manifest path component: {value!r}")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def download_one(video: dict[str, Any], root: Path) -> dict[str, Any]:
    destination = root / safe_name(video["subject"]) / safe_name(video["activity"])
    destination.mkdir(parents=True, exist_ok=True)
    final = destination / safe_name(video["filename"])
    expected_size = video["size_bytes"]
    expected_hash = video["sha256"]
    if final.exists() and final.stat().st_size == expected_size and sha256(final) == expected_hash:
        return {"path": str(final), "status": "already_verified", "sha256": expected_hash}

    source = video["download_url"]
    parsed = urlparse(source)
    if parsed.scheme != "https" or parsed.hostname != "data.mendeley.com":
        raise ValueError(f"Unexpected Mendeley URL: {source}")
    with requests.Session() as gateway:
        redirect = gateway.get(source, allow_redirects=False, timeout=30)
        redirect.raise_for_status()
        if redirect.status_code not in {302, 307}:
            raise ValueError(f"Expected public file redirect, got {redirect.status_code}")
        signed_url = redirect.headers["Location"]
    signed_host = urlparse(signed_url).hostname or ""
    if not signed_host.endswith(".s3.eu-west-1.amazonaws.com"):
        raise ValueError(f"Unexpected signed download host: {signed_host}")

    part = final.with_suffix(final.suffix + ".part")
    part.unlink(missing_ok=True)
    direct = requests.Session()
    direct.trust_env = False
    try:
        with direct.get(signed_url, stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            with part.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        actual_size = part.stat().st_size
        actual_hash = sha256(part)
        if actual_size != expected_size or actual_hash != expected_hash:
            raise ValueError(
                f"Integrity mismatch for {video['filename']}: {actual_size}, {actual_hash}"
            )
        os.replace(part, final)
        return {"path": str(final), "status": "downloaded_verified", "sha256": actual_hash}
    finally:
        direct.close()
        part.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if (
        manifest.get("kind") != "CAUCAFALL_V4_PUBLIC_AVI_METADATA"
        or manifest.get("version") != 4
        or manifest.get("video_count") != 100
        or len(manifest.get("videos", [])) != 100
    ):
        raise ValueError("Expected the complete frozen CAUCAFall v4 AVI manifest")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"kind": "CAUCAFALL_V4_DOWNLOAD", "status": "running", "files": []}
    for index, video in enumerate(manifest["videos"], start=1):
        try:
            result = download_one(video, args.output_dir)
            report["files"].append({"index": index, **result})
        except Exception as exc:
            report["files"].append(
                {
                    "index": index,
                    "status": "failed",
                    "filename": video["filename"],
                    "error": str(exc),
                }
            )
            report["status"] = "failed"
            args.report.write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            raise
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"{index}/100 {video['subject']}/{video['activity']}/{video['filename']}", flush=True)
    report["status"] = "verified"
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
