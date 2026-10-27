#!/usr/bin/env python3
"""Run pinned Local Qwen on available chronological candidate views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from fallguard.semantic.providers.local_qwen import LocalQwenProvider
from fallguard.semantic.requests import candidate_request


def clip_metrics(rows: list[dict[str, Any]]) -> dict[str, int | float | None]:
    grouped: dict[str, dict[str, Any]] = {}
    for row in rows:
        clip = grouped.setdefault(
            str(row["video_id"]),
            {"expected": row["expected"], "predicted_fall": False},
        )
        if clip["expected"] != row["expected"]:
            raise ValueError("one video has conflicting weak clip labels")
        clip["predicted_fall"] = clip["predicted_fall"] or row["predicted"] == "fall"
    tp = sum(item["expected"] == "fall" and item["predicted_fall"] for item in grouped.values())
    fp = sum(item["expected"] == "not_fall" and item["predicted_fall"] for item in grouped.values())
    fn = sum(item["expected"] == "fall" and not item["predicted_fall"] for item in grouped.values())
    tn = sum(
        item["expected"] == "not_fall" and not item["predicted_fall"] for item in grouped.values()
    )
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None
    return {
        "clips": len(grouped),
        "true_positive_clips": tp,
        "false_positive_clips": fp,
        "false_negative_clips": fn,
        "true_negative_clips": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    bundle = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    candidates = bundle.get("candidates", [])
    if args.limit is not None:
        candidates = candidates[: args.limit]
    if not candidates:
        parser.error("candidate manifest contains no selected candidates")

    provider = LocalQwenProvider(args.model_path, model_name="Qwen3.5-4B")
    try:
        provider.load()
        rows = []
        for index, candidate in enumerate(candidates, start=1):
            assessment = provider.review(candidate_request(candidate))
            row = {
                "candidate_id": candidate["candidate_id"],
                "video_id": candidate["video_id"],
                "subject_id": candidate["subject_id"],
                "expected": candidate["expected_semantic_decision_weak"],
                "predicted": assessment.decision,
                "assessment": assessment.model_dump(mode="json"),
            }
            rows.append(row)
            print(
                json.dumps(
                    {
                        "progress": f"{index}/{len(candidates)}",
                        "candidate_id": candidate["candidate_id"],
                        "predicted": assessment.decision,
                        "latency_ms": assessment.latency_ms,
                    }
                ),
                flush=True,
            )
            report = {
                "evaluation_kind": "LOCAL_QWEN_ZERO_SHOT_WEAK_LABEL_SCREEN",
                "formal_ground_truth": False,
                "human_confirmation_required": True,
                "model": "Qwen3.5-4B",
                "model_revision": args.model_revision,
                "input_mode": "available_chronological_person_views",
                "candidate_count": len(rows),
                "event_level_labels_available": False,
                "metrics_against_weak_clip_labels": clip_metrics(rows),
                "rows": rows,
            }
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    finally:
        provider.close()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
