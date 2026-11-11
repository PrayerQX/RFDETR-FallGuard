#!/usr/bin/env python3
"""Select complete-view positive alerts for a label-blind temporal verifier experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from fallguard.alert import has_complete_views
from fallguard.schemas import FallEvent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    run = json.loads(args.online_report.read_text(encoding="utf-8"))
    if run["status"] != "passed":
        raise ValueError("Complete online run required")
    candidates = []
    for v in run["videos"]:
        events = {e["event_id"]: FallEvent.model_validate(e) for e in v["events"]}
        for alert in v["alerts"]:
            if not alert["should_alert"]:
                continue
            event = events[alert["event_id"]]
            if not has_complete_views(event):
                continue
            images = {
                f.role.value: f.model_dump(mode="json")
                for f in event.keyframes
                if f.person_crop or f.full_frame
            }
            candidates.append(
                {
                    "candidate_id": event.event_id,
                    "video_id": v["video_id"],
                    "track_id": event.track_id,
                    "candidate_kind": event.metadata.get("candidate_kind", "original"),
                    "images": images,
                }
            )
    result = {
        "status": "passed",
        "formal_ground_truth": False,
        "selection_uses_labels": False,
        "source_manifest_sha256": run["manifest_sha256"],
        "source_online_sha256": sha(args.online_report),
        "candidate_selection": "three-view alert from online pipeline; no human labels",
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("selected", len(candidates), "positive three-view events")


if __name__ == "__main__":
    main()
