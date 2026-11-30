#!/usr/bin/env python3
"""Wait for the current-code development run, then compare and score only safe carryforwards."""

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


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8-sig")))


def run(command: list[str], log: Path) -> None:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    log.write_text(result.stdout + "\n[stderr]\n" + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(f"Command failed ({result.returncode}): {command[1]}; see {log}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=int, default=14400)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "finalization-status.json"
    final: dict[str, Any] = {
        "status": "waiting_for_online_run",
        "online": str(args.online.resolve()),
    }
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
        final.update(status="timed_out")
        status_path.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 2
    if online.get("status") != "passed" or len(online.get("videos", [])) != 123:
        final.update(
            status="online_run_not_passed",
            online_status=online.get("status"),
            completed_videos=len(online.get("videos", [])),
        )
        status_path.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 2

    comparison_dir = output / "review-comparison"
    if comparison_dir.exists() and any(comparison_dir.iterdir()):
        raise ValueError("Comparison output must be new or empty")
    base = ROOT / "artifacts/event-acceptance-20261128"
    prior = ROOT / "artifacts/event-acceptance-20261126"
    label_dir = prior / "label-release-candidate"
    try:
        run(
            [
                sys.executable,
                str(ROOT / "scripts/compare_reviewed_event_rerun.py"),
                "--online",
                str(args.online),
                "--baseline-online",
                str(prior / "online-all/online-report.json"),
                "--baseline-review-data",
                str(prior / "review-current-final/review-data.json"),
                "--notes",
                str(base / "human-review-notes.original.json"),
                "--adjudication",
                str(base / "cross-track-adjudication.json"),
                "--release",
                str(base / "release-approved.json"),
                "--label-dir",
                str(label_dir),
                "--output-dir",
                str(comparison_dir),
            ],
            output / "compare.log",
        )
    except RuntimeError as exc:
        final.update(status="comparison_failed", error=str(exc))
        status_path.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 2
    comparison = read(comparison_dir / "comparison-summary.json")
    if comparison.get("status") != "ready_for_signed_development_rescore":
        final.update(status="human_delta_review_required", issues=comparison.get("issues"))
        status_path.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 2
    release_dir = ROOT / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81"
    bundle = comparison_dir / "prediction-bundle.json"
    score_path = output / "amended-label-development-score.json"
    if score_path.exists():
        raise FileExistsError(score_path)
    try:
        run(
            [
                sys.executable,
                str(ROOT / "scripts/evaluate_reviewed_events.py"),
                "--annotation-dir",
                str(release_dir),
                "--manifest",
                str(ROOT / "data/processed/gmdcsa24/manifest.json"),
                "--release",
                str(release_dir / "release-approved.json"),
                "--predictions",
                str(bundle),
                "--output-json",
                str(score_path),
            ],
            output / "score.log",
        )
    except RuntimeError as exc:
        final.update(status="scoring_failed", error=str(exc))
        status_path.write_text(
            json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return 2
    score = read(score_path)
    final.update(
        status="scored_current_code_development",
        online_sha256=sha256(args.online),
        prediction_bundle_sha256=sha256(bundle),
        score_sha256=sha256(score_path),
        execution_fingerprint=online["execution_fingerprint"],
        expected_videos=123,
        scored_videos=score["scored_video_count"],
        tp=score["true_positive_events"],
        fp=score["false_positive_events"],
        fn=score["false_negative_events"],
        f1=score["f1"],
        label_version=score["label_version"],
    )
    status_path.write_text(json.dumps(final, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(final, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
