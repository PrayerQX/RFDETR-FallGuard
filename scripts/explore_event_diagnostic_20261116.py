#!/usr/bin/env python3
"""Run a clearly limited frame-overlap diagnostic on S1-S3 saved alerts."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from fallguard.evaluation.annotations import event_blockers, human_confirmed, read_jsonl
from fallguard.evaluation.event import EventEvaluator, EventMatchProtocol
from fallguard.schemas import GroundTruthEvent, PredictedEvent

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    base = ROOT / "artifacts/ai-assistance/20261017/development-snapshot"
    paths = [
        base / name
        for name in ("video_reviews.jsonl", "ground_truth_events.jsonl", "uncertain_segments.jsonl")
    ]
    videos, events, uncertain = [read_jsonl(p) for p in paths]
    online_path = ROOT / "artifacts/acceptance-20261028/context-online-all/online-report.json"
    online = json.loads(online_path.read_text(encoding="utf8"))
    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    manifest = {
        x["video_id"]: x
        for x in json.loads(manifest_path.read_text(encoding="utf8"))["records"]
        if x["subject_id"] in (1, 2, 3)
    }
    if online["status"] != "passed" or len(videos) != 123 or len(online["videos"]) != 123:
        raise ValueError("Complete successful S1-S3 run required")
    by_video = {v["video_id"]: v for v in videos}
    if (
        len(by_video) != 123
        or set(by_video) != set(manifest)
        or set(by_video) != {x["video_id"] for x in online["videos"]}
        or online["manifest_sha256"] != sha(manifest_path)
        or any(x["frames"] != manifest[x["video_id"]]["frames"] for x in online["videos"])
    ):
        raise ValueError("Video scope mismatch")
    grouped = collections.defaultdict(list)
    for event in events:
        if event["video_id"] not in by_video:
            raise ValueError("Event outside S1-S3 scope")
        grouped[event["video_id"]].append(event)
    unresolved = {x["video_id"] for x in uncertain if x.get("review_status") != "resolved"}
    included = []
    excluded = []
    for v in videos:
        vid = v["video_id"]
        reasons = []
        if not human_confirmed(v, video=True):
            reasons.append("video_not_human_confirmed")
        if (
            v.get("human_review_completed") is True
            and v.get("ai_reviewed_at")
            and v.get("reviewed_at")
            and v["reviewed_at"] < v["ai_reviewed_at"]
        ):
            reasons.append("review_date_precedes_ai_draft")
        if vid in unresolved or any(
            s.get("review_status") != "resolved" for s in v.get("uncertain_segments", [])
        ):
            reasons.append("unresolved_segment")
        if v["video_decision"] not in ("fall", "not_fall") or (
            v["video_decision"] == "fall"
        ) != bool(grouped[vid]):
            reasons.append("video_event_inconsistency")
        for event in grouped[vid]:
            reasons.extend(event_blockers(event, v))
        if reasons:
            excluded.append({"video_id": vid, "reasons": sorted(set(reasons))})
        else:
            included.append(vid)
    include_set = set(included)
    truths = [
        GroundTruthEvent(
            event_id=e["ground_truth_event_id"],
            source_id=e["video_id"],
            session_id="diagnostic",
            start_time=e["start_frame"],
            end_time=e["end_frame_exclusive"],
        )
        for e in events
        if e["video_id"] in include_set
    ]
    predictions = []
    predictions_by_id = {}
    all_statuses: collections.Counter[str] = collections.Counter()
    selected_statuses: collections.Counter[str] = collections.Counter()
    for v in online["videos"]:
        event_map = {e["event_id"]: e for e in v["events"]}
        for alert in v["alerts"]:
            if not alert["should_alert"]:
                continue
            e = event_map[alert["event_id"]]
            all_statuses[e["status"]] += 1
            if v["video_id"] not in include_set:
                continue
            start, end = e["start_frame"], e["end_frame"]
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end <= v["frames"]
            ):
                raise ValueError("Invalid or missing predicted endpoint")
            pred = PredictedEvent(
                event_id=e["event_id"],
                source_id=v["video_id"],
                session_id="diagnostic",
                start_time=start,
                end_time=end,
            )
            predictions.append(pred)
            predictions_by_id[e["event_id"]] = e
            selected_statuses[e["status"]] += 1
    evaluator = EventEvaluator(EventMatchProtocol(0.3, None, "and", "ignore_track"))
    matches = evaluator.match(truths, predictions)
    tp, fp, fn = len(matches), len(predictions) - len(matches), len(truths) - len(matches)
    result = {
        "kind": "EXPLORATORY_FRAME_OVERLAP_DIAGNOSTIC_NOT_FORMAL",
        "formal_accuracy": False,
        "warning": (
            "Predicted endpoints include video truncation and review-window closure, "
            "not confirmed fall end; identity mapping is not verified. "
            "Scores are diagnostic, not valid event accuracy."
        ),
        "scope": (
            "S1-S3 development; exclude whole videos with unconfirmed or present censoring "
            "and other review issues; rule remains draft"
        ),
        "matching": {
            "temporal_iou_min": 0.3,
            "coordinates": "original frame",
            "one_to_one": True,
            "identity": "ignored, unverified",
            "predicted_end_convention": (
                "recorded closing frame treated as exclusive for this diagnostic only"
            ),
        },
        "source_sha256": {
            str(p.relative_to(ROOT)): sha(p)
            for p in [*paths, online_path, manifest_path, Path(__file__).resolve()]
        },
        "included_video_count": len(included),
        "included_fall_videos": sum(by_video[x]["video_decision"] == "fall" for x in included),
        "included_nonfall_videos": sum(
            by_video[x]["video_decision"] == "not_fall" for x in included
        ),
        "excluded_video_count": len(excluded),
        "exclusion_reasons": dict(
            collections.Counter(reason for x in excluded for reason in x["reasons"])
        ),
        "ground_truth_events": len(truths),
        "predicted_alert_events": len(predictions),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
        "all_alert_status_counts": dict(all_statuses),
        "included_alert_status_counts": dict(selected_statuses),
        "included_videos": included,
        "excluded_videos": excluded,
        "matches": [
            {
                "ground_truth_id": m.ground_truth_id,
                "prediction_id": m.predicted_id,
                "temporal_iou": m.temporal_iou,
                "prediction_status": predictions_by_id[m.predicted_id]["status"],
            }
            for m in matches
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k not in ("included_videos", "excluded_videos", "matches")
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
