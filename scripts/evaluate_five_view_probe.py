#!/usr/bin/env python3
"""Compare five-view verification against recorded complete-view video alerts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_motion_rechecks import metrics

from fallguard.alert import has_complete_views
from fallguard.schemas import FallEvent


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", required=True, type=Path)
    p.add_argument("--comparison", required=True, type=Path)
    p.add_argument("--candidate-manifest", required=True, type=Path)
    p.add_argument("--probe-input", required=True, type=Path)
    p.add_argument("--probe-report", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    online = json.loads(args.online_report.read_text(encoding="utf-8"))
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    inputs = json.loads(args.probe_input.read_text(encoding="utf-8"))
    qwen = json.loads(args.probe_report.read_text(encoding="utf-8"))
    candidate_manifest = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    if (
        online["status"] != "passed"
        or comparison["online_report_sha256"] != sha(args.online_report)
        or inputs["status"] != "passed"
        or qwen["status"] != "passed"
        or qwen["input_sha256"] != sha(args.probe_input)
        or inputs["source_candidate_sha256"] != sha(args.candidate_manifest)
        or candidate_manifest["source_online_sha256"] != sha(args.online_report)
    ):
        raise ValueError("Run provenance or completion mismatch")
    tested = {x["candidate_id"]: x for x in qwen["rows"]}
    if len(tested) != len(inputs["candidates"]) or set(tested) != {
        c["candidate_id"] for c in inputs["candidates"]
    }:
        raise ValueError("Incomplete five-view outputs")
    skipped = {c["candidate_id"] for c in inputs["skipped"]}
    comparison_by_id = {r["video_id"]: r for r in comparison["rows"]}
    rows = []
    used = set()
    untested = set()
    for v in online["videos"]:
        vid = v["video_id"]
        events = {x["event_id"]: FallEvent.model_validate(x) for x in v["events"]}
        positive = []
        for alert in v["alerts"]:
            eid = alert["event_id"]
            if not alert["should_alert"] or not has_complete_views(events[eid]):
                continue
            if eid in tested:
                used.add(eid)
                if tested[eid]["assessment"]["decision"] == "fall":
                    positive.append(eid)
            elif eid in skipped:
                untested.add(eid)
                positive.append(eid)
            else:
                raise ValueError(f"Positive event absent from probe selection: {eid}")
        previous = comparison_by_id[vid]
        rows.append(
            {
                "video_id": vid,
                "expected": previous["expected"],
                "three_view_gate": previous["posthoc_three_views_only"],
                "five_view_verified": bool(positive),
            }
        )
    if used != set(tested) or untested != skipped:
        raise ValueError("Probe results or boundary skips did not map exactly")
    result = {
        "kind": "EXPLORATORY_OFFLINE_FIVE_VIEW_VERIFIER",
        "formal_accuracy": False,
        "development_tuning_overlap": True,
        "additional_future_scene_frames": "up to 1.5 seconds after existing after frame",
        "not_integrated_online": True,
        "boundary_fallback": "retain original three-view alert",
        "online_report_sha256": sha(args.online_report),
        "probe_input_sha256": sha(args.probe_input),
        "probe_report_sha256": sha(args.probe_report),
        "verified_candidates": len(tested),
        "boundary_fallback_candidates": len(skipped),
        "three_view_gate": metrics(rows, "three_view_gate"),
        "five_view_verified": metrics(rows, "five_view_verified"),
        "lost_positive_videos": [
            r["video_id"]
            for r in rows
            if r["expected"] and r["three_view_gate"] and not r["five_view_verified"]
        ],
        "removed_false_alert_videos": [
            r["video_id"]
            for r in rows
            if not r["expected"] and r["three_view_gate"] and not r["five_view_verified"]
        ],
        "rows": rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "verified_candidates",
                    "boundary_fallback_candidates",
                    "three_view_gate",
                    "five_view_verified",
                    "lost_positive_videos",
                    "removed_false_alert_videos",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
