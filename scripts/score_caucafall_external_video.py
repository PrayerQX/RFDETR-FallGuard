"""Score the preregistered CAUCAFall v4 video decision without tuning on results."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, cast


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = read(args.manifest)
    online = read(args.online)
    if manifest.get("kind") != "CAUCAFALL_V4_PUBLIC_AVI_METADATA" or len(manifest["videos"]) != 100:
        raise ValueError("Expected the full CAUCAFall v4 AVI manifest")
    if online.get("source_manifest_sha256") != sha256(args.manifest):
        raise ValueError("Inference report is bound to a different source manifest")
    if online.get("status") not in {"passed", "complete_with_failures"}:
        raise ValueError("External inference did not attempt all videos")
    if len(online.get("videos", [])) != 100:
        raise ValueError("Inference report has fewer than 100 video results")
    by_id = {item["file_id"]: item for item in online["videos"]}
    if len(by_id) != 100:
        raise ValueError("Inference report has duplicate or missing file IDs")
    if {item["file_id"] for item in manifest["videos"]} != set(by_id):
        raise ValueError("Inference report does not cover exactly the frozen video set")

    tp = fp = fn = tn = 0
    rows = []
    for source in manifest["videos"]:
        result = by_id[source["file_id"]]
        truth = source["video_label"] == "fall"
        valid = result["status"] == "passed"
        decision = (
            any(alert["should_alert"] for alert in result.get("alerts", [])) if valid else None
        )
        if valid:
            if truth and decision:
                tp += 1
            elif truth:
                fn += 1
            elif decision:
                fp += 1
            else:
                tn += 1
        rows.append(
            {
                "file_id": source["file_id"],
                "subject": source["subject"],
                "activity": source["activity"],
                "truth": source["video_label"],
                "status": result["status"],
                "predicted_fall": decision,
                "alert_count": sum(alert["should_alert"] for alert in result.get("alerts", [])),
                "duplicate_suppression_count": sum(
                    alert.get("suppressed_duplicate_of_event_id") is not None
                    for alert in result.get("alerts", [])
                ),
                "frames": result.get("frames"),
                "wall_seconds": result.get("wall_seconds"),
                "error": result.get("error"),
            }
        )
    valid_count = tp + fp + fn + tn
    unavailable = 100 - valid_count
    times = [row["wall_seconds"] for row in rows if row["wall_seconds"] is not None]
    score = {
        "kind": "CAUCAFALL_V4_PROSPECTIVE_VIDEO_SCORE",
        "scope": "all 100 publisher AVI files; 50 fall and 50 ADL",
        "independent_status": "subject_to_source_overlap_audit",
        "decision_rule": (
            "Any should_alert=true in a successfully processed full video predicts fall"
        ),
        "technical_failure_rule": (
            "Failed or partial inference is no decision, never TN; classification metrics use "
            "successful videos only, while all-video correctness counts failures as incorrect."
        ),
        "total_videos": 100,
        "successful_decisions": valid_count,
        "unavailable_decisions": unavailable,
        "coverage": valid_count / 100,
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "true_negative": tn,
        "precision_on_successful": ratio(tp, tp + fp),
        "recall_on_successful": ratio(tp, tp + fn),
        "f1_on_successful": ratio(2 * tp, 2 * tp + fp + fn),
        "specificity_on_successful": ratio(tn, tn + fp),
        "correct_decisions_all_videos": tp + tn,
        "correct_decision_rate_all_videos": (tp + tn) / 100,
        "wall_seconds_total": sum(times),
        "wall_seconds_median": statistics.median(times) if times else None,
        "rows": rows,
        "source_sha256": {"manifest": sha256(args.manifest), "online": sha256(args.online)},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"coverage={valid_count}/100 TP={tp} FP={fp} FN={fn} TN={tn} F1={score['f1_on_successful']}"
    )


if __name__ == "__main__":
    main()
