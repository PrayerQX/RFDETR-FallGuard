#!/usr/bin/env python3
"""Audit a four-frame experiment against prior five-frame development results."""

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
    for name in ("online", "five-comparison", "input", "report", "output"):
        p.add_argument("--" + name, required=True, type=Path)
    a = p.parse_args()
    online = json.loads(a.online.read_text(encoding="utf8"))
    old = json.loads(a.five_comparison.read_text(encoding="utf8"))
    inputs = json.loads(a.input.read_text(encoding="utf8"))
    report = json.loads(a.report.read_text(encoding="utf8"))
    if (
        online["status"] != "passed"
        or inputs["status"] != "passed"
        or report["status"] != "passed"
        or inputs["source_online_sha256"] != sha(a.online)
        or report["input_sha256"] != sha(a.input)
        or old["online_report_sha256"] != sha(a.online)
    ):
        raise ValueError("Missing or mismatched provenance")
    tested = {r["candidate_id"]: r for r in report["rows"]}
    if set(tested) != {c["candidate_id"] for c in inputs["candidates"]}:
        raise ValueError("Incomplete results")
    skipped = {c["candidate_id"] for c in inputs["skipped"]}
    old_rows = {r["video_id"]: r for r in old["rows"]}
    rows = []
    used = set()
    for v in online["videos"]:
        previous = old_rows[v["video_id"]]
        events = {e["event_id"]: FallEvent.model_validate(e) for e in v["events"]}
        positive = previous["five_view_verified"]
        unclear = False
        for alert in v["alerts"]:
            if not alert["should_alert"] or has_complete_views(events[alert["event_id"]]):
                continue
            eid = alert["event_id"]
            if eid in skipped:
                unclear = True
            elif eid in tested:
                used.add(eid)
                decision = tested[eid]["assessment"]["decision"]
                positive |= decision == "fall"
                unclear |= decision == "uncertain"
            else:
                raise ValueError(f"Incomplete candidate absent: {eid}")
        rows.append(
            {
                "video_id": v["video_id"],
                "expected": previous["expected"],
                "five_only": previous["five_view_verified"],
                "with_incomplete_context": positive,
                "unresolved_incomplete": unclear,
            }
        )
    if used != set(tested):
        raise ValueError("Unused results")
    result = {
        "kind": "EXPLORATORY_OFFLINE_CONTEXT_COMBINATION",
        "formal_accuracy": False,
        "note": (
            "Development data used for tuning; combines separately run semantic outputs, "
            "not an end-to-end evaluation. Context unavailable or uncertain is not counted "
            "as an alert."
        ),
        "online_sha256": sha(a.online),
        "five_comparison_sha256": sha(a.five_comparison),
        "probe_input_sha256": sha(a.input),
        "probe_report_sha256": sha(a.report),
        "verified_candidates": len(tested),
        "skipped": len(skipped),
        "five_only": metrics(rows, "five_only"),
        "combined": metrics(rows, "with_incomplete_context"),
        "new_true_positives": [
            r["video_id"]
            for r in rows
            if r["expected"] and r["with_incomplete_context"] and not r["five_only"]
        ],
        "new_false_positives": [
            r["video_id"]
            for r in rows
            if not r["expected"] and r["with_incomplete_context"] and not r["five_only"]
        ],
        "unresolved_videos": [r["video_id"] for r in rows if r["unresolved_incomplete"]],
        "rows": rows,
    }
    if a.output.exists():
        raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps({k: v for k, v in result.items() if k != "rows"}, ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    main()
