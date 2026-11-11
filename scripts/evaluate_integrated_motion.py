#!/usr/bin/env python3
"""Compare actual integrated online alerts with and without motion rechecks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_motion_rechecks import metrics

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online-report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = json.loads(args.online_report.read_text(encoding="utf-8"))
    if report["status"] != "passed" or len(report["videos"]) != 123:
        raise ValueError("The complete 123-video online run must pass first")
    videos_path = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    videos = {
        x["video_id"]: x
        for x in (json.loads(line) for line in videos_path.read_text(encoding="utf-8").splitlines())
    }
    old_path = ROOT / "artifacts/full-rerun-1080ti-20261018/full-cascade-vs-ai-draft.json"
    old = {x["video_id"]: x for x in json.loads(old_path.read_text(encoding="utf-8"))["rows"]}
    if set(videos) != set(old) or set(videos) != {r["video_id"] for r in report["videos"]}:
        raise ValueError("Video scopes differ")
    rows = []
    for video in report["videos"]:
        vid = video["video_id"]
        expected = videos[vid]["video_decision"] == "fall"
        if expected != old[vid]["expected_fall"]:
            raise ValueError(f"Video label changed: {vid}")
        added = {e["event_id"] for e in video["rechecks"]}
        alerts = video["alerts"]
        if video["semantic_unavailable_alerts"] or any(
            a["semantic_assessment"] is None for a in alerts
        ):
            raise ValueError(f"Semantic assessment unavailable: {vid}")
        previous = any(a["should_alert"] and a["event_id"] not in added for a in alerts)
        combined = any(a["should_alert"] for a in alerts)
        events = {event["event_id"]: event for event in video["events"]}
        if any(a["event_id"] not in events for a in alerts):
            raise ValueError(f"Alert missing its event: {vid}")
        complete = set()
        for event_id, event in events.items():
            frames = {
                f["role"]: f
                for f in event["keyframes"]
                if f.get("person_crop") or f.get("full_frame")
            }
            if all(role in frames for role in ("before", "during", "after")) and (
                frames["before"]["frame_id"]
                < frames["during"]["frame_id"]
                < frames["after"]["frame_id"]
            ):
                complete.add(event_id)
        simulated_complete = any(a["should_alert"] and a["event_id"] in complete for a in alerts)
        rows.append(
            {
                "video_id": vid,
                "expected": expected,
                "historical": old[vid]["final_predicted_fall"],
                "online_without_motion": previous,
                "online_with_motion": combined,
                "posthoc_three_views_only": simulated_complete,
                "motion_recheck_count": len(added),
                "alert_count": len(alerts),
            }
        )
    out = {
        "kind": "ACTUAL_ONLINE_DEVELOPMENT_SET_COMPARISON",
        "formal_accuracy": False,
        "development_tuning_overlap": True,
        "online_report_sha256": sha(args.online_report),
        "historical_report_sha256": sha(old_path),
        "video_reviews_sha256": sha(videos_path),
        "historical": metrics(rows, "historical"),
        "online_without_motion": metrics(rows, "online_without_motion"),
        "online_with_motion": metrics(rows, "online_with_motion"),
        "posthoc_three_views_only": metrics(rows, "posthoc_three_views_only"),
        "posthoc_three_views_note": (
            "Offline policy simulation; incomplete-view alerts suppressed, "
            "not a separately executed pipeline."
        ),
        "posthoc_lost_falls": [
            r["video_id"]
            for r in rows
            if r["expected"] and r["online_with_motion"] and not r["posthoc_three_views_only"]
        ],
        "posthoc_removed_false_alerts": [
            r["video_id"]
            for r in rows
            if not r["expected"] and r["online_with_motion"] and not r["posthoc_three_views_only"]
        ],
        "new_tp_video_ids": [
            r["video_id"]
            for r in rows
            if r["expected"] and not r["online_without_motion"] and r["online_with_motion"]
        ],
        "new_fp_video_ids": [
            r["video_id"]
            for r in rows
            if not r["expected"] and not r["online_without_motion"] and r["online_with_motion"]
        ],
        "motion_recheck_count": sum(r["motion_recheck_count"] for r in rows),
        "rows": rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                k: out[k]
                for k in (
                    "historical",
                    "online_without_motion",
                    "online_with_motion",
                    "posthoc_three_views_only",
                    "posthoc_lost_falls",
                    "posthoc_removed_false_alerts",
                    "new_tp_video_ids",
                    "new_fp_video_ids",
                    "motion_recheck_count",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
