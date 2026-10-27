#!/usr/bin/env python3
"""Exploratory agreement against AI-assisted S1-S3 drafts; never sign a formal release."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from validate_1080ti import sha256, write_json


def confusion(rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = sum(r["draft_decision"] == "fall" and r["temporal_candidate"] for r in rows)
    fp = sum(r["draft_decision"] == "not_fall" and r["temporal_candidate"] for r in rows)
    fn = sum(r["draft_decision"] == "fall" and not r["temporal_candidate"] for r in rows)
    tn = sum(r["draft_decision"] == "not_fall" and not r["temporal_candidate"] for r in rows)
    return {
        "videos": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision_vs_draft": tp / (tp + fp) if tp + fp else None,
        "recall_vs_draft": tp / (tp + fn) if tp + fn else None,
        "specificity_vs_draft": tn / (tn + fp) if tn + fp else None,
        "f1_vs_draft": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def plot_confusion(path: Path, values: dict[str, Any]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    matrix = [[values["tn"], values["fp"]], [values["fn"], values["tp"]]]
    fig, ax = plt.subplots(figsize=(6, 5), dpi=160)
    image = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(max(x) for x in matrix))
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            ax.text(
                x,
                y,
                str(value),
                ha="center",
                va="center",
                fontsize=18,
                color="white" if value > max(max(r) for r in matrix) * 0.5 else "black",
            )
    ax.set_xticks([0, 1], ["No candidate", ">=1 candidate"])
    ax.set_yticks([0, 1], ["No fall", "Fall"])
    ax.set_xlabel("Temporal frontend produced a candidate")
    ax.set_ylabel("AI-assisted draft video label")
    ax.set_title("S1-S3 temporal candidate coverage vs AI-assisted draft")
    fig.colorbar(image, ax=ax, label="Videos")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_priority_queue(
    path: Path, rows: list[dict[str, Any]], qwen_disagreements: Counter[str]
) -> int:
    selected = []
    for row in rows:
        reasons = []
        if row["draft_review_status"] != "reviewed":
            reasons.append("draft label needs adjudication")
        if row["draft_decision"] == "fall" and not row["temporal_candidate"]:
            reasons.append("draft fall without temporal candidate")
        if row["draft_decision"] == "not_fall" and row["temporal_candidate"]:
            reasons.append("temporal candidate on draft negative")
        qwen_disagreement_count = qwen_disagreements[row["video_id"]]
        if qwen_disagreement_count:
            reasons.append("Qwen disagrees with AI visual draft")
        if reasons:
            selected.append(
                {
                    **row,
                    "qwen_disagreement_candidates": qwen_disagreement_count,
                    "review_reasons": "; ".join(reasons),
                }
            )
    selected.sort(
        key=lambda r: (
            r["draft_review_status"] == "reviewed",
            -r["temporal_candidate_count"],
            r["video_id"],
        )
    )
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "video_id",
                "subject_id",
                "draft_decision",
                "draft_review_status",
                "temporal_candidate",
                "temporal_candidate_count",
                "qwen_disagreement_candidates",
                "review_reasons",
            ],
        )
        writer.writeheader()
        writer.writerows(selected)
    return len(selected)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--draft",
        type=Path,
        default=root / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl",
    )
    parser.add_argument(
        "--candidate-draft",
        type=Path,
        default=root / "artifacts/ai-assistance/20261017/candidate_reviews.jsonl",
    )
    parser.add_argument("--batch", type=Path, default=root / "artifacts/batch-1080ti-20261018")
    parser.add_argument(
        "--qwen",
        type=Path,
        default=root / "artifacts/ai-draft-1080ti-20261018/qwen-candidates.json",
    )
    parser.add_argument("--output", type=Path, default=root / "artifacts/ai-draft-1080ti-20261018")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    labels = [
        json.loads(x) for x in args.draft.read_text(encoding="utf-8").splitlines() if x.strip()
    ]
    assert len(labels) == 123 and len({r["video_id"] for r in labels}) == 123
    assert all(
        r["subject_id"] in (1, 2, 3) and r["video_decision"] in ("fall", "not_fall") for r in labels
    )
    batch = json.loads((args.batch / "report.json").read_text(encoding="utf-8"))
    assert batch["status"] == "passed" and batch["expected_videos"] == 123
    rows = []
    for label in labels:
        video_id = label["video_id"]
        result = json.loads(
            (args.batch / "events" / f"{video_id}.json").read_text(encoding="utf-8")
        )
        assert result["video_id"] == video_id
        rows.append(
            {
                "video_id": video_id,
                "subject_id": label["subject_id"],
                "draft_decision": label["video_decision"],
                "draft_review_status": label["review_status"],
                "temporal_candidate": result["predicted_event_count"] > 0,
                "temporal_candidate_count": result["predicted_event_count"],
            }
        )
    overall = confusion(rows)
    by_subject = {f"S{s}": confusion([r for r in rows if r["subject_id"] == s]) for s in (1, 2, 3)}
    by_status = {
        status: confusion([r for r in rows if r["draft_review_status"] == status])
        for status in sorted({r["draft_review_status"] for r in rows})
    }
    rank = sorted(
        rows,
        key=lambda r: (
            r["draft_decision"] == ("fall" if r["temporal_candidate"] else "not_fall"),
            -r["temporal_candidate_count"],
            r["video_id"],
        ),
    )
    report = {
        "evaluation_kind": "AI_ASSISTED_DRAFT_EXPLORATORY_AGREEMENT",
        "formal_ground_truth": False,
        "human_review_required": True,
        "scope": "S1-S3 all 123 videos; no S4",
        "draft_sha256": sha256(args.draft),
        "batch_report_sha256": sha256(args.batch / "report.json"),
        "notes": [
            "Labels have draft rule v0.1 and are not a signed release.",
            "AI-assisted labels may have been influenced by prior model evidence.",
            "The high-recall frontend confirms lying posture with semantic review disabled; "
            "its events are candidates, not final fall alarms.",
            "Video confusion describes candidate coverage and workload, not end-to-end "
            "fall detection accuracy or independent test performance.",
        ],
        "small_temporal_candidate_vs_draft": overall,
        "small_by_subject": by_subject,
        "small_by_draft_status": by_status,
        "small_video_rows": rows,
        "disagreement_video_ids": [
            r["video_id"]
            for r in rank
            if r["draft_decision"] != ("fall" if r["temporal_candidate"] else "not_fall")
        ],
        "temporal_candidates_on_draft_negative_videos": sum(
            r["temporal_candidate_count"] for r in rows if r["draft_decision"] == "not_fall"
        ),
        "event_metrics_available": False,
        "event_metrics_unavailable_reason": (
            "draft event boundaries and person associations need human adjudication"
        ),
    }
    qwen_disagreements: Counter[str] = Counter()
    if args.qwen.is_file():
        qwen = json.loads(args.qwen.read_text(encoding="utf-8"))
        assert len(qwen["rows"]) == 30 and qwen["status"] == "passed"
        visual = [
            json.loads(x)
            for x in args.candidate_draft.read_text(encoding="utf-8").splitlines()
            if x.strip()
        ]
        by_key = {(r["model_variant"], r["candidate_id"]): r for r in visual}
        assert len(by_key) == 30
        comparison = []
        for row in qwen["rows"]:
            draft = by_key[(row["variant"], row["candidate_id"])]
            comparison.append(
                {
                    "variant": row["variant"],
                    "candidate_id": row["candidate_id"],
                    "video_id": row["video_id"],
                    "ai_visual_decision": draft["ai_visual_decision"],
                    "qwen_decision": row["decision"],
                    "agrees": draft["ai_visual_decision"] == row["decision"],
                    "latency_seconds": row["latency_seconds"],
                }
            )
        assert len(comparison) == 30
        qwen_disagreements = Counter(r["video_id"] for r in comparison if not r["agrees"])
        report["qwen_candidate_agreement"] = {
            "candidates": 30,
            "unique_videos": len({r["video_id"] for r in comparison}),
            "by_variant": dict(Counter(r["variant"] for r in comparison)),
            "agreement_count": sum(r["agrees"] for r in comparison),
            "ai_visual_counts": dict(Counter(r["ai_visual_decision"] for r in comparison)),
            "qwen_counts": dict(Counter(r["qwen_decision"] for r in comparison)),
            "confusion": {
                a: dict(
                    Counter(r["qwen_decision"] for r in comparison if r["ai_visual_decision"] == a)
                )
                for a in ("fall", "not_fall", "uncertain")
            },
            "rows": comparison,
        }
        report["qwen_report_sha256"] = sha256(args.qwen)
    report["priority_queue_videos"] = write_priority_queue(
        args.output / "manual-review-priority.csv", rows, qwen_disagreements
    )
    write_json(args.output / "exploratory-agreement.json", report)
    plot_confusion(args.output / "draft-confusion.png", overall)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"small_video_rows"}},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
