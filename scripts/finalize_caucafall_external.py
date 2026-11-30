"""Wait for the first external run and score it with the preregistered scorer."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/s4-readiness-20261129"


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=14400)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "finalization-status.json"
    if status_path.exists():
        raise FileExistsError(status_path)
    deadline = time.monotonic() + args.timeout_seconds
    while time.monotonic() < deadline:
        try:
            online = read(args.online)
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(5)
            continue
        if online.get("status") != "running":
            break
        time.sleep(10)
    else:
        save(status_path, {"status": "timed_out"})
        return 2
    if (
        online.get("status") not in {"passed", "complete_with_failures"}
        or len(online.get("videos", [])) != 100
    ):
        save(
            status_path,
            {
                "status": "first_run_incomplete",
                "online_status": online.get("status"),
                "attempted": len(online.get("videos", [])),
            },
        )
        return 2
    prereg = read(BASE / "external-test-preregistration.json")
    paths = {
        "external_runner": ROOT / "scripts/run_caucafall_external_once.py",
        "video_scorer": ROOT / "scripts/score_caucafall_external_video.py",
        "locked_protocol": ROOT / "docs/external_test_protocol_locked_20261130.md",
        "public_avi_manifest": BASE / "caucafall-v4-public-avi-metadata.json",
        "pipeline_freeze": BASE / "freeze-current-development-pipeline.json",
    }
    mismatches = [name for name, path in paths.items() if sha256(path) != prereg["sha256"][name]]
    if mismatches:
        save(status_path, {"status": "preregistration_hash_mismatch", "files": mismatches})
        return 2
    score_path = output / "video-score.json"
    if score_path.exists():
        raise FileExistsError(score_path)
    command = [
        sys.executable,
        str(paths["video_scorer"]),
        "--manifest",
        str(paths["public_avi_manifest"]),
        "--online",
        str(args.online),
        "--output",
        str(score_path),
    ]
    scored = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    (output / "score.log").write_text(
        scored.stdout + "\n[stderr]\n" + scored.stderr, encoding="utf-8"
    )
    if scored.returncode:
        save(status_path, {"status": "scorer_failed", "returncode": scored.returncode})
        return 2
    score = read(score_path)
    save(
        status_path,
        {
            "status": "first_external_video_score_complete",
            "online_status": online["status"],
            "attempted": len(online["videos"]),
            "coverage": score["coverage"],
            "tp": score["true_positive"],
            "fp": score["false_positive"],
            "fn": score["false_negative"],
            "tn": score["true_negative"],
            "f1_on_successful": score["f1_on_successful"],
            "online_sha256": sha256(args.online),
            "score_sha256": sha256(score_path),
        },
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
