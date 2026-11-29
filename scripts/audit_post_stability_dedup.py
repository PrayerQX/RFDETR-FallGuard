#!/usr/bin/env python3
"""Replay cautious dedup using historical decisions and independently cached endpoints."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    online = json.loads(a.online.read_text(encoding="utf8"))
    replay = json.loads(a.replay.read_text(encoding="utf8"))
    if (
        online["status"] != "passed"
        or replay["status"] != "passed"
        or len(online["videos"]) != 123
        or len(replay["videos"]) != 123
        or online["manifest_sha256"] != replay["manifest_sha256"]
    ):
        raise ValueError("Scope or run provenance mismatch")
    cache = {v["video_id"]: v for v in replay["videos"]}
    if len(cache) != 123 or set(cache) != {v["video_id"] for v in online["videos"]}:
        raise ValueError("Video scope differs")
    counts: collections.Counter[str] = collections.Counter()
    changes = []
    for video in online["videos"]:
        events = {e["event_id"]: e for e in video["events"]}
        notified = {}
        for alert in video["alerts"]:
            if not alert["should_alert"]:
                continue
            event = events[alert["event_id"]]
            parent_id = event["metadata"].get("parent_event_id")
            parent = events[parent_id] if parent_id else event
            if any(parent[k] != event[k] for k in ("source_id", "session_id", "track_id")):
                raise ValueError("Cross-scope parent")
            key = parent["event_id"]
            matches = [
                e
                for e in cache[video["video_id"]]["events"]
                if e["track_id"] == parent["track_id"] and e["start_frame"] == parent["start_frame"]
            ]
            if len(matches) != 1:
                raise ValueError(f"Replay parent not uniquely matched: {video['video_id']}")
            frame = matches[0]["metadata"].get("fall_end_confirmed_at_frame")
            counts["positive_candidates"] += 1
            if key not in notified:
                notified[key] = event["event_id"]
                counts["first_notifications"] += 1
            elif parent_id and type(frame) is int and event["start_frame"] > frame:
                counts["retained_possible_new_event"] += 1
                changes.append(
                    {
                        "video_id": video["video_id"],
                        "candidate_id": event["event_id"],
                        "parent_id": parent_id,
                        "new_motion_frame": event["start_frame"],
                        "stable_confirmed_frame": frame,
                    }
                )
            else:
                counts["suppressed_same_episode"] += 1
    result = {
        "status": "passed",
        "kind": "OFFLINE_CAUTIONARY_DEDUP_REPLAY",
        "formal_accuracy": False,
        "note": (
            "Historical Qwen decisions combined with separately replayed endpoints; linked by "
            "track and start frame. Parent links do not prove same person or physical fall. "
            "This is not a new end-to-end run."
        ),
        "source_sha256": {
            str(x): hashlib.sha256(x.read_bytes()).hexdigest() for x in (a.online, a.replay)
        },
        "counts": dict(counts),
        "retained_possible_new_events": changes,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps({"status": result["status"], "counts": result["counts"]}))


if __name__ == "__main__":
    main()
