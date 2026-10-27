#!/usr/bin/env python3
"""Summarize the complete staged Small-to-Qwen pass against unsigned video drafts."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from summarize_semantic_cascade import binary_metrics, summarize
from validate_1080ti import sha256, write_json

from fallguard.config import load_config


def plot_stage_chart(path: Path, stages: dict[str, dict[str, Any]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(stages)
    positives = [stages[name]["tp"] for name in names]
    negatives = [stages[name]["fp"] for name in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5), dpi=160)
    left = ax.bar(x - 0.2, positives, width=0.38, label="Draft fall: signal / 62", color="#1769aa")
    right = ax.bar(
        x + 0.2,
        negatives,
        width=0.38,
        label="Draft no-fall: signal / 61",
        color="#df7940",
    )
    ax.bar_label(left)
    ax.bar_label(right)
    ax.set_xticks(x, names, rotation=13, ha="right")
    ax.set_ylabel("Videos with stage signal or alert")
    ax.set_ylim(0, 70)
    ax.set_title("S1-S3 staged screening against AI-assisted draft (exploratory)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def stage_confusion(rows: list[dict[str, Any]], signal: str) -> dict[str, int]:
    return {
        "tp": sum(row["draft_fall"] and row[signal] for row in rows),
        "fp": sum(not row["draft_fall"] and row[signal] for row in rows),
        "fn": sum(row["draft_fall"] and not row[signal] for row in rows),
        "tn": sum(not row["draft_fall"] and not row[signal] for row in rows),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=root / "artifacts/ai-draft-full-1080ti-20261018",
    )
    args = parser.parse_args()
    frontend_path = args.bundle_root / "small-frontend.json"
    candidate_path = args.bundle_root / "semantic/semantic-candidate-manifest.json"
    qwen_path = args.bundle_root / "qwen/qwen-candidates.json"
    frontend = json.loads(frontend_path.read_text(encoding="utf-8"))
    bundle = json.loads(candidate_path.read_text(encoding="utf-8"))
    qwen = json.loads(qwen_path.read_text(encoding="utf-8"))
    config_path = root / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    config = load_config(config_path)
    assert config.alert.alert_on_semantic_fall
    assert not config.alert.alert_on_semantic_uncertain
    assert not config.alert.high_temporal_risk_can_alert
    ablation_path = args.bundle_root / "temporal-ablation.json"
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    assert ablation["status"] == "passed" and len(ablation["rows"]) == 123
    assert frontend["formal_ground_truth"] is False
    assert bundle["formal_ground_truth"] is False
    assert qwen["formal_ground_truth"] is False and qwen["status"] == "passed"
    assert qwen["manifest_sha256"] == {"small": sha256(candidate_path)}
    assert len(frontend["rows"]) == 123
    assert len(bundle["candidates"]) == len(qwen["rows"]) == 176
    candidates = {item["candidate_id"]: item for item in bundle["candidates"]}
    assert len(candidates) == 176
    semantic_rows = []
    for row in qwen["rows"]:
        assert row["status"] == "passed" and row["variant"] == "small"
        candidate = candidates[row["candidate_id"]]
        assert row["video_id"] == candidate["video_id"]
        refs = [
            (
                candidate["images"][role].get("person_crop")
                or candidate["images"][role]["full_frame"]
            )["sha256"]
            for role in ("before", "during", "after")
        ]
        assert row["image_sha256"] == refs
        semantic_rows.append(
            {
                "candidate_id": row["candidate_id"],
                "video_id": row["video_id"],
                "expected": candidate["expected_semantic_decision_weak"],
                "predicted": row["decision"],
                "latency_seconds": row["latency_seconds"],
            }
        )
    semantic_path = args.bundle_root / "qwen/semantic-adapter-for-summary.json"
    write_json(
        semantic_path,
        {
            "evaluation_kind": "AI_ASSISTED_DRAFT_OFFLINE_SEMANTIC_ADAPTER",
            "formal_ground_truth": False,
            "model": "Qwen3.5-4B",
            "source_qwen_sha256": sha256(qwen_path),
            "rows": semantic_rows,
        },
    )
    cascade = summarize(
        [(frontend_path, frontend)],
        semantic_path,
        json.loads(semantic_path.read_text(encoding="utf-8")),
    )
    status_by_video = {row["video_id"]: row["draft_review_status"] for row in frontend["rows"]}
    for row in cascade["rows"]:
        row["draft_review_status"] = status_by_video[row["video_id"]]
    cascade["evaluation_kind"] = "AI_ASSISTED_DRAFT_OFFLINE_FULL_CASCADE"
    cascade["formal_ground_truth"] = False
    cascade["independent_test"] = False
    cascade["label_provenance"] = "AI_ASSISTED_DRAFT_v0.1"
    cascade["source_qwen_sha256"] = sha256(qwen_path)
    cascade["alert_policy_config_sha256"] = sha256(config_path)
    cascade["notes"] = [
        "Qwen used offline before/during/after bundles from the temporal event starts.",
        "Candidate crop selection is not identical to the online frame-buffer selector.",
        "Qwen 'fall' is treated as a video alert if any candidate for that video is 'fall'.",
        "Draft video labels are unsigned and may be influenced by prior model evidence.",
        "Candidate-specific event ground truth and confirmed event boundaries are unavailable.",
    ]
    cascade["metrics_by_subject"] = {
        f"S{subject}": binary_metrics(
            [row for row in cascade["rows"] if row["subject_id"] == subject]
        )
        for subject in (1, 2, 3)
    }
    cascade["subject_stage_diagnostics"] = {
        f"S{subject}": {
            "conservative_temporal": stage_confusion(
                [row for row in ablation["rows"] if row["subject_id"] == subject],
                "baseline_event",
            ),
            "high_recall_temporal": stage_confusion(
                [row for row in ablation["rows"] if row["subject_id"] == subject],
                "high_recall_event",
            ),
            "qwen_filtered_alert": {
                "tp": cascade["metrics_by_subject"][f"S{subject}"]["true_positive_clips"],
                "fp": cascade["metrics_by_subject"][f"S{subject}"]["false_positive_clips"],
                "fn": cascade["metrics_by_subject"][f"S{subject}"]["false_negative_clips"],
                "tn": cascade["metrics_by_subject"][f"S{subject}"]["true_negative_clips"],
            },
        }
        for subject in (1, 2, 3)
    }
    cascade["metrics_by_draft_status"] = {
        status: binary_metrics(
            [row for row in cascade["rows"] if row["draft_review_status"] == status]
        )
        for status in sorted(set(status_by_video.values()))
    }
    cascade["semantic_decision_counts"] = dict(Counter(row["predicted"] for row in semantic_rows))
    conflicts = [
        row["candidate_id"]
        for row in qwen["rows"]
        if row["assessment"]["model_recommends_alert"] is not None
        and row["assessment"]["model_recommends_alert"] != (row["decision"] == "fall")
    ]
    cascade["provider_alert_recommendation_conflict_candidate_ids"] = conflicts
    stage_fields = {
        "Detector fallen": "raw_fallen",
        "Tracked fallen/lying": "tracked_fall_or_lying",
        "Conservative temporal": "baseline_event",
        "High-recall temporal": "high_recall_event",
    }
    stages = {
        name: {
            "tp": ablation["stage_video_signal_vs_draft"][field]["draft_fall_with_signal"],
            "fp": ablation["stage_video_signal_vs_draft"][field]["draft_no_fall_with_signal"],
        }
        for name, field in stage_fields.items()
    }
    stages["Qwen-filtered alert"] = {
        "tp": cascade["metrics_against_weak_clip_labels"]["true_positive_clips"],
        "fp": cascade["metrics_against_weak_clip_labels"]["false_positive_clips"],
    }
    cascade["staged_video_signal_counts"] = stages
    cascade["temporal_ablation_sha256"] = sha256(ablation_path)
    plot_stage_chart(args.bundle_root / "staged-screening.png", stages)
    cascade["candidate_weak_label_decision_counts"] = {
        label: dict(Counter(row["predicted"] for row in semantic_rows if row["expected"] == label))
        for label in ("fall", "not_fall")
    }
    with (args.bundle_root / "qwen-candidate-review.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "candidate_id",
                "video_id",
                "draft_video_label",
                "qwen_decision",
                "qwen_reason",
                "before_frame",
                "during_frame",
                "after_frame",
                "missing_person_crop_roles",
                "latency_seconds",
            ],
        )
        writer.writeheader()
        qwen_by_id = {row["candidate_id"]: row for row in qwen["rows"]}
        for candidate in bundle["candidates"]:
            images = candidate["images"]
            qwen_row = qwen_by_id[candidate["candidate_id"]]
            writer.writerow(
                {
                    "candidate_id": candidate["candidate_id"],
                    "video_id": candidate["video_id"],
                    "draft_video_label": candidate["expected_semantic_decision_weak"],
                    "qwen_decision": qwen_row["decision"],
                    "qwen_reason": qwen_row["assessment"]["reason"],
                    "before_frame": images["before"]["frame_id"],
                    "during_frame": images["during"]["frame_id"],
                    "after_frame": images["after"]["frame_id"],
                    "missing_person_crop_roles": ",".join(
                        role
                        for role in ("before", "during", "after")
                        if images[role]["person_crop"] is None
                    ),
                    "latency_seconds": qwen_row["latency_seconds"],
                }
            )
    frontend_by_video = {row["video_id"]: row for row in frontend["rows"]}
    priority_rows = []
    for row in cascade["rows"]:
        reasons = []
        if row["draft_review_status"] == "needs_adjudication":
            reasons.append("draft video label needs adjudication")
        if row["expected_fall"] != row["final_predicted_fall"]:
            reasons.append("final Qwen video decision disagrees with draft")
        if not reasons:
            continue
        priority_rows.append(
            {
                "video_id": row["video_id"],
                "subject_id": row["subject_id"],
                "draft_video_label": "fall" if row["expected_fall"] else "not_fall",
                "draft_review_status": row["draft_review_status"],
                "temporal_candidate_count": frontend_by_video[row["video_id"]][
                    "predicted_event_count"
                ],
                "qwen_fall_candidate_count": row["semantic_fall_event_count"],
                "final_video_alert": row["final_predicted_fall"],
                "review_reasons": "; ".join(reasons),
            }
        )
    priority_rows.sort(
        key=lambda row: (
            row["draft_review_status"] != "needs_adjudication",
            -row["qwen_fall_candidate_count"],
            row["video_id"],
        )
    )
    with (args.bundle_root / "full-round-priority.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "video_id",
                "subject_id",
                "draft_video_label",
                "draft_review_status",
                "temporal_candidate_count",
                "qwen_fall_candidate_count",
                "final_video_alert",
                "review_reasons",
            ],
        )
        writer.writeheader()
        writer.writerows(priority_rows)
    cascade["priority_review_video_count"] = len(priority_rows)
    cascade["final_disagreement_video_ids"] = [
        row["video_id"]
        for row in cascade["rows"]
        if row["expected_fall"] != row["final_predicted_fall"]
    ]
    output = args.bundle_root / "full-cascade-vs-ai-draft.json"
    write_json(output, cascade)
    print(
        json.dumps(
            {
                "output": str(output),
                "stage_counts": cascade["stage_counts"],
                "video_metrics_vs_draft": cascade["metrics_against_weak_clip_labels"],
                "semantic_decisions": cascade["semantic_decision_counts"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
