#!/usr/bin/env python3
"""Combine real online alert decisions with a new prompt on the exact five images."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from evaluate_motion_rechecks import metrics


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("online", "comparison", "input", "report", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    online = json.loads(a.online.read_text(encoding="utf8"))
    old = json.loads(a.comparison.read_text(encoding="utf8"))
    inputs = json.loads(a.input.read_text(encoding="utf8"))
    report = json.loads(a.report.read_text(encoding="utf8"))
    if (
        online["status"] != "passed"
        or inputs["status"] != "passed"
        or report["status"] != "passed"
        or old["online_sha256"] != sha(a.online)
        or inputs["source_online_sha256"] != sha(a.online)
        or report["input_sha256"] != sha(a.input)
    ):
        raise ValueError("Run provenance or completion mismatch")
    chosen = {c["candidate_id"] for c in inputs["candidates"]}
    semantic = {r["candidate_id"]: r for r in report["rows"]}
    if (
        set(semantic) != chosen
        or len(chosen) != len(inputs["candidates"])
        or len(semantic) != len(report["rows"])
    ):
        raise ValueError("Candidates and results do not correspond one-to-one")
    previous = {r["video_id"]: r for r in old["rows"]}
    rows = []
    used = set()
    for video in online["videos"]:
        vid = video["video_id"]
        was = previous[vid]
        flags = []
        for alert in video["alerts"]:
            eid = alert["event_id"]
            if eid in semantic:
                used.add(eid)
                flags.append(semantic[eid]["assessment"]["decision"] == "fall")
            else:
                flags.append(alert["should_alert"])
        if any(a["should_alert"] for a in video["alerts"]) != was["actual"]:
            raise ValueError("Original comparison differs from recorded alerts")
        rows.append(
            {
                "video_id": vid,
                "expected": was["expected"],
                "actual": was["actual"],
                "reprompt": any(flags),
            }
        )
    if used != chosen:
        raise ValueError("Missing candidate decisions")
    result = {
        "kind": "EXPLORATORY_EXACT_IMAGE_REPROMPT_COMBINATION",
        "formal_accuracy": False,
        "note": (
            "New prompt was selected using development cases; these are actual Qwen calls "
            "on the same saved images combined with other recorded decisions, "
            "not a new full end-to-end run."
        ),
        "online_sha256": sha(a.online),
        "comparison_sha256": sha(a.comparison),
        "input_sha256": sha(a.input),
        "report_sha256": sha(a.report),
        "verified_candidates": len(chosen),
        "actual": metrics(rows, "actual"),
        "reprompt": metrics(rows, "reprompt"),
        "removed_false_alerts": [
            r["video_id"] for r in rows if not r["expected"] and r["actual"] and not r["reprompt"]
        ],
        "new_false_alerts": [
            r["video_id"] for r in rows if not r["expected"] and not r["actual"] and r["reprompt"]
        ],
        "new_missed_falls": [
            r["video_id"] for r in rows if r["expected"] and r["actual"] and not r["reprompt"]
        ],
        "recovered_falls": [
            r["video_id"] for r in rows if r["expected"] and not r["actual"] and r["reprompt"]
        ],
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
