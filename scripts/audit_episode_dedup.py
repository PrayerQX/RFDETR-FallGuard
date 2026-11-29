#!/usr/bin/env python3
"""Replay parent-linked episode deduplication on saved online alert decisions."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    run = json.loads(a.input.read_text(encoding="utf8"))
    if run["status"] != "passed" or len(run["videos"]) != 123:
        raise ValueError("A completed 123-video run is required")
    counts: collections.Counter[str] = collections.Counter()
    rows = []
    for video in run["videos"]:
        events = {e["event_id"]: e for e in video["events"]}
        notified: dict[tuple[str, str, int, str], str] = {}
        before = after = False
        for alert in video["alerts"]:
            if not alert["should_alert"]:
                continue
            e = events[alert["event_id"]]
            parent_id = e["metadata"].get("parent_event_id")
            if parent_id:
                parent = events.get(parent_id)
                if parent is None or any(
                    parent[k] != e[k] for k in ("source_id", "session_id", "track_id")
                ):
                    raise ValueError(f"Invalid parent association: {e['event_id']}")
            key = (e["source_id"], e["session_id"], e["track_id"], parent_id or e["event_id"])
            before = True
            counts["positive_candidates"] += 1
            if key in notified:
                counts["suppressed_duplicate"] += 1
                rows.append(
                    {
                        "video_id": video["video_id"],
                        "suppressed_event_id": e["event_id"],
                        "first_event_id": notified[key],
                        "episode_id": key[-1],
                    }
                )
            else:
                notified[key] = e["event_id"]
                counts["episode_notifications"] += 1
                after = True
        if before != after:
            raise ValueError("Video-level alert unexpectedly changed")
    result = {
        "status": "passed",
        "kind": "OFFLINE_PARENT_LINKED_DEDUP_REPLAY",
        "formal_accuracy": False,
        "source_sha256": hashlib.sha256(a.input.read_bytes()).hexdigest(),
        "video_count": len(run["videos"]),
        "counts": dict(counts),
        "note": (
            "Saved decisions replayed in recorded order; parent links are tracker associations, "
            "not human identity or proof of identical physical events."
        ),
        "suppressed": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"status": result["status"], "counts": result["counts"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
