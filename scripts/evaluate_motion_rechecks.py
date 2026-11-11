#!/usr/bin/env python3
"""Compare historical alerts and extra motion-review alerts on S1-S3 development data."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(rows: list[dict[str, Any]], field: str) -> dict[str, int | float | None]:
    c = Counter(
        "tp"
        if r["expected"] and r[field]
        else "fn"
        if r["expected"]
        else "fp"
        if r[field]
        else "tn"
        for r in rows
    )
    tp, fn, fp, tn = c["tp"], c["fn"], c["fp"], c["tn"]
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "accuracy": (tp + tn) / len(rows),
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--qwen-report", type=Path, required=True)
    p.add_argument("--context", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    bundle = json.loads(args.input.read_text(encoding="utf-8"))
    qwen = json.loads(args.qwen_report.read_text(encoding="utf-8"))
    old_path = ROOT / "artifacts/full-rerun-1080ti-20261018/full-cascade-vs-ai-draft.json"
    old = json.loads(old_path.read_text(encoding="utf-8"))
    videos_path = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    videos = {
        r["video_id"]: r
        for r in (json.loads(line) for line in videos_path.read_text(encoding="utf-8").splitlines())
    }
    if (
        bundle["status"] != "passed"
        or qwen["status"] != "passed"
        or qwen["manifest_sha256"] != {"small": sha(args.input)}
    ):
        raise ValueError("Candidate manifest or Qwen report incomplete / hash mismatch")
    candidates = {c["candidate_id"]: c for c in bundle["candidates"]}
    outputs = {r["candidate_id"]: r for r in qwen["rows"]}
    if (
        len(candidates) != len(bundle["candidates"])
        or set(candidates) != set(outputs)
        or any(r["status"] != "passed" for r in outputs.values())
    ):
        raise ValueError("Candidate and Qwen outputs differ")
    contexts = {}
    if args.context:
        replay = json.loads(args.context.read_text(encoding="utf-8"))
        contexts = {c["candidate_id"]: c for c in replay["candidates"]}
        if replay["status"] != "passed" or set(contexts) != set(candidates):
            raise ValueError("Context replay candidates differ")
        for key, item in candidates.items():
            other = contexts[key]
            if item["trigger_seconds"] != other["trigger_seconds"] or any(
                item["images"][role]["person_crop"]["sha256"]
                != other["images"][role]["person_crop"]["sha256"]
                for role in ("before", "during", "after")
            ):
                raise ValueError(f"Context replay image mismatch: {key}")
    by_video = defaultdict(list)
    for key, candidate in candidates.items():
        row = outputs[key]
        if row["video_id"] != candidate["video_id"]:
            raise ValueError("video identity mismatch")
        by_video[candidate["video_id"]].append(row)
    result = []
    for row in old["rows"]:
        video_id = row["video_id"]
        expected = videos[video_id]["video_decision"] == "fall"
        if row["expected_fall"] != expected:
            raise ValueError(f"Video label changed: {video_id}")
        previous = row["final_predicted_fall"]
        extra = any(v["decision"] == "fall" for v in by_video[video_id])
        active = (
            any(
                v["decision"] == "fall"
                and contexts[v["candidate_id"]]["trigger_context"]["active_event"]
                for v in by_video[video_id]
            )
            if contexts
            else False
        )
        result.append(
            {
                "video_id": video_id,
                "expected": expected,
                "previous": previous,
                "motion_only": extra,
                "combined": previous or extra,
                "combined_active_event": previous or active,
                "extra_candidate_count": len(by_video[video_id]),
                "motion_decisions": [v["decision"] for v in by_video[video_id]],
            }
        )
    if len(result) != 123:
        raise ValueError("Expected all 123 S1-S3 videos")
    report = {
        "kind": "EXPLORATORY_DEVELOPMENT_SET_OFFLINE_COMPARISON",
        "formal_accuracy": False,
        "selection_tuned_on_four_reviewed_development_videos": True,
        "combined_definition": "historical video alert OR new motion-candidate Qwen fall",
        "limitation": (
            "Offline combination, not an integrated production-pipeline run; "
            "candidate tuning and evaluation share development videos."
        ),
        "candidate_count": len(candidates),
        "qwen_decisions": dict(Counter(r["decision"] for r in outputs.values())),
        "hashes": {
            "candidate_manifest": sha(args.input),
            "qwen_report": sha(args.qwen_report),
            "historical_report": sha(old_path),
            "video_reviews": sha(videos_path),
        },
        "baseline": metrics(result, "previous"),
        "motion_only": metrics(result, "motion_only"),
        "combined": metrics(result, "combined"),
        "combined_active_event": metrics(result, "combined_active_event") if contexts else None,
        "active_event_candidate_count": sum(
            c["trigger_context"]["active_event"] for c in contexts.values()
        )
        if contexts
        else None,
        "new_true_positive_video_ids": [
            r["video_id"] for r in result if r["expected"] and not r["previous"] and r["combined"]
        ],
        "new_false_positive_video_ids": [
            r["video_id"]
            for r in result
            if not r["expected"] and not r["previous"] and r["combined"]
        ],
        "rows": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in (
                    "candidate_count",
                    "qwen_decisions",
                    "baseline",
                    "motion_only",
                    "combined",
                    "combined_active_event",
                    "active_event_candidate_count",
                    "new_true_positive_video_ids",
                    "new_false_positive_video_ids",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
