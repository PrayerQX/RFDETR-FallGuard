#!/usr/bin/env python3
"""Diagnostic combination of online alert decisions and causal cache-replay endpoints."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import statistics
from pathlib import Path

from fallguard.evaluation.event import EventEvaluator, EventMatchProtocol
from fallguard.schemas import GroundTruthEvent, PredictedEvent

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--cache",
        type=Path,
        default=ROOT / "artifacts/endpoint-dedup-20261118/cache-replay-all/report.json",
    )
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    op = ROOT / "artifacts/acceptance-20261028/context-online-all/online-report.json"
    cp = a.cache.resolve()
    dp = (
        ROOT
        / "artifacts/ai-assistance/20261116-two-event-confirmation/event-overlap-diagnostic-v2.json"
    )
    ep = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/ground_truth_events.jsonl"
    vp = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    online, cache, previous = [json.loads(x.read_text(encoding="utf8")) for x in (op, cp, dp)]
    events = [json.loads(s) for s in ep.read_text(encoding="utf8").splitlines() if s.strip()]
    videos = {
        v["video_id"]: v
        for v in (json.loads(s) for s in vp.read_text(encoding="utf8").splitlines() if s.strip())
    }
    if (
        online["status"] != "passed"
        or cache["status"] != "passed"
        or len(online["videos"]) != 123
        or len(cache["videos"]) != 123
        or previous["source_sha256"][str(ep.relative_to(ROOT))] != sha(ep)
        or previous["source_sha256"][str(vp.relative_to(ROOT))] != sha(vp)
        or online["manifest_sha256"] != cache["manifest_sha256"]
    ):
        raise ValueError("Incomplete or mismatched provenance")
    by_cache = {v["video_id"]: v for v in cache["videos"]}
    if set(videos) != {v["video_id"] for v in online["videos"]} or set(videos) != set(by_cache):
        raise ValueError("Video scopes differ")
    rows = []
    counts: collections.Counter[str] = collections.Counter()
    for video in online["videos"]:
        vid = video["video_id"]
        online_events = {e["event_id"]: e for e in video["events"]}
        replay = by_cache[vid]["events"]
        seen = set()
        episodes = []
        for alert in video["alerts"]:
            if not alert["should_alert"]:
                continue
            candidate = online_events[alert["event_id"]]
            parent_id = candidate["metadata"].get("parent_event_id") or candidate["event_id"]
            parent = online_events[parent_id]
            if any(candidate[k] != parent[k] for k in ("source_id", "session_id", "track_id")):
                raise ValueError("Parent association crosses scope")
            if parent_id in seen:
                continue
            seen.add(parent_id)
            matches = [
                e
                for e in replay
                if e["track_id"] == parent["track_id"] and e["start_frame"] == parent["start_frame"]
            ]
            if len(matches) != 1:
                raise ValueError(f"Replay event is not uniquely linked by track/start: {vid}")
            estimate = matches[0]["metadata"].get("fall_end_frame_exclusive_estimate")
            status = matches[0]["metadata"].get("fall_end_estimate_status")
            if status not in ("estimated", "unavailable") or (status == "estimated") != (
                estimate is not None
            ):
                raise ValueError("Invalid estimate status")
            if estimate is not None and not parent["start_frame"] < estimate <= video["frames"]:
                raise ValueError("Invalid endpoint estimate")
            # A motion recheck may start long after its parent. Never attach an earlier
            # stability estimate to that later candidate as its endpoint.
            candidate_start = candidate["start_frame"]
            if estimate is not None and estimate <= candidate_start:
                estimate = None
                status = "stale_before_first_alert_candidate"
            episodes.append(
                {
                    "episode_id": parent_id,
                    "first_alert_event_id": candidate["event_id"],
                    "track_id": parent["track_id"],
                    "start_frame": candidate_start,
                    "parent_start_frame": parent["start_frame"],
                    "estimated_end_frame_exclusive": estimate,
                    "status": status,
                }
            )
            counts["episodes"] += 1
            counts[status] += 1
        rows.append({"video_id": vid, "episodes": episodes})
    if set(videos) != {r["video_id"] for r in rows}:
        raise ValueError("Missing replay results")
    eligible = set(previous["included_videos"])
    scoring = []
    missing = []
    for row in rows:
        if row["video_id"] not in eligible:
            continue
        if any(e["status"] != "estimated" for e in row["episodes"]):
            missing.append(row["video_id"])
        else:
            scoring.append(row["video_id"])
    scored = set(scoring)
    truth = [
        GroundTruthEvent(
            event_id=e["ground_truth_event_id"],
            source_id=e["video_id"],
            session_id="diagnostic",
            start_time=e["start_frame"],
            end_time=e["end_frame_exclusive"],
        )
        for e in events
        if e["video_id"] in scored
    ]
    predictions = [
        PredictedEvent(
            event_id=e["episode_id"],
            source_id=r["video_id"],
            session_id="diagnostic",
            start_time=e["start_frame"],
            end_time=e["estimated_end_frame_exclusive"],
        )
        for r in rows
        if r["video_id"] in scored
        for e in r["episodes"]
    ]
    matches = EventEvaluator(EventMatchProtocol(0.3, None, "and", "ignore_track")).match(
        truth, predictions
    )
    gt = {x.event_id: x for x in truth}
    pred = {x.event_id: x for x in predictions}
    errors = [pred[m.predicted_id].end_time - gt[m.ground_truth_id].end_time for m in matches]
    tp = len(matches)
    fp = len(predictions) - tp
    fn = len(truth) - tp
    result = {
        "kind": "EXPLORATORY_CACHED_ENDPOINT_AND_DEDUP_DIAGNOSTIC",
        "formal_accuracy": False,
        "note": (
            "Historical Qwen alerts and separate cached-detector replay linked by track/start; "
            "person identity unverified, estimated ends provisional, and videos with incomplete "
            "predictions excluded. Not an end-to-end rerun or formal event metric."
        ),
        "source_sha256": {str(x.relative_to(ROOT)): sha(x) for x in (op, cp, dp, ep, vp)},
        "endpoint_counts_all_episodes": dict(counts),
        "eligible_before_prediction_exclusions": len(eligible),
        "video_exclusions_due_to_missing_predicted_endpoint": sorted(missing),
        "scored_video_count": len(scoring),
        "scored_fall_videos": sum(videos[x]["video_decision"] == "fall" for x in scoring),
        "scored_nonfall_videos": sum(videos[x]["video_decision"] == "not_fall" for x in scoring),
        "truth_events": len(truth),
        "predicted_episodes": len(predictions),
        "matched": tp,
        "unmatched_predictions": fp,
        "unmatched_truth": fn,
        "precision_diagnostic": tp / (tp + fp) if tp + fp else None,
        "recall_diagnostic": tp / (tp + fn) if tp + fn else None,
        "f1_diagnostic": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "matched_endpoint_mean_absolute_error_frames": statistics.mean(abs(x) for x in errors)
        if errors
        else None,
        "matches": [
            {
                "truth_id": m.ground_truth_id,
                "prediction_id": m.predicted_id,
                "tiou": m.temporal_iou,
                "end_error_frames": pred[m.predicted_id].end_time - gt[m.ground_truth_id].end_time,
            }
            for m in matches
        ],
        "scored_videos": sorted(scoring),
        "rows": rows,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {k: v for k, v in result.items() if k not in ("matches", "scored_videos", "rows")},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
