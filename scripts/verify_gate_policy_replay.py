#!/usr/bin/env python3
"""Replay recorded semantic assessments through the opt-in three-view alert policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from fallguard.alert import AlertManager
from fallguard.config import AlertConfig
from fallguard.implementation_fingerprint import execution_fingerprint
from fallguard.schemas import FallEvent, MotionState, SemanticAssessment

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--online-report", required=True, type=Path)
    p.add_argument("--comparison", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run = json.loads(args.online_report.read_text(encoding="utf-8"))
    comparison = json.loads(args.comparison.read_text(encoding="utf-8"))
    if run["status"] != "passed" or comparison["online_report_sha256"] != sha(args.online_report):
        raise ValueError("Online report or comparison is incomplete or mismatched")
    expected = {r["video_id"]: r for r in comparison["rows"]}
    config = AlertConfig.model_validate(run["effective_config"]["alert"])
    config.require_complete_views_for_alert = True
    manager = AlertManager(config)
    rows = []
    verified = 0
    for v in run["videos"]:
        events = {e["event_id"]: FallEvent.model_validate(e) for e in v["events"]}
        decisions = []
        for old in v["alerts"]:
            if old["semantic_assessment"] is None:
                raise ValueError("Semantic assessment missing")
            decision = manager.decide(
                events[old["event_id"]],
                MotionState(old["temporal_state"]),
                SemanticAssessment.model_validate(old["semantic_assessment"]),
            )
            decisions.append(decision.should_alert)
            verified += 1
        actual = any(decisions)
        if actual != expected[v["video_id"]]["posthoc_three_views_only"]:
            raise ValueError(f"Policy mismatch for {v['video_id']}")
        rows.append({"video_id": v["video_id"], "should_alert": actual, "events": len(decisions)})
    result = {
        "status": "passed",
        "kind": "RECORDED_ASSESSMENT_POLICY_REPLAY",
        "formal_accuracy": False,
        "not_a_new_qwen_inference": True,
        "online_report_sha256": sha(args.online_report),
        "comparison_sha256": sha(args.comparison),
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "videos": len(rows),
        "alert_decisions_replayed": verified,
        "rows": rows,
    }
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: result[k] for k in ("status", "videos", "alert_decisions_replayed")}))


if __name__ == "__main__":
    main()
