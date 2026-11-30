"""Transcode the 15 first-test false positives and build a local human review page."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-json", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--ffmpeg", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    review = json.loads(args.review_json.read_text(encoding="utf-8"))
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if review.get("kind") != "POSTHOC_FALSE_POSITIVE_REVIEW_AID" or review.get("count") != 15:
        raise ValueError("Expected exactly 15 first-test false positives")
    by_id = {item["file_id"]: item for item in manifest["videos"]}
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    media = output / "mp4"
    media.mkdir(exist_ok=True)
    rows = []
    for index, item in enumerate(review["videos"], start=1):
        source = Path(item["source_video_path"])
        expected = by_id[item["file_id"]]
        if sha256(source) != expected["sha256"]:
            raise ValueError(f"Publisher AVI hash changed: {source}")
        target = media / f"{index:02d}-{source.stem}.mp4"
        if not target.exists():
            command = [
                str(args.ffmpeg.resolve()),
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ]
            subprocess.run(command, check=True)
        views = []
        for frame in item["alerts"][0]["context_keyframes"]:
            path = frame.get("person_crop_path")
            if path and Path(path).is_file():
                views.append(
                    {
                        "role": frame["role"],
                        "frame": frame["frame_id"],
                        "url": Path(path).resolve().as_uri(),
                    }
                )
        rows.append(
            {
                "index": index,
                "subject": item["subject"],
                "activity": item["activity"],
                "filename": item["filename"],
                "file_id": item["file_id"],
                "video_url": target.as_uri(),
                "avi_sha256": expected["sha256"],
                "mp4_sha256": sha256(target),
                "alert_count": item["alert_count"],
                "alerts": item["alerts"],
                "members": [{"views": views}],
            }
        )
        print(f"{index}/15 {item['subject']}/{item['activity']}", flush=True)
    payload = {"kind": "CAUCAFALL_FALSE_POSITIVE_HUMAN_REVIEW", "rows": rows}
    (output / "review-data.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    data = json.dumps(payload, ensure_ascii=False).replace("<", "\\u003c")
    html = (
        (Path(__file__).parent / "templates/caucafall_false_positive_review.html")
        .read_text(encoding="utf-8")
        .replace("__DATA__", data)
    )
    (output / "review.html").write_text(html, encoding="utf-8")
    print(output / "review.html")


if __name__ == "__main__":
    main()
