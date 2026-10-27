#!/usr/bin/env python3
"""Build a current video disagreement queue without rewriting prior run metrics."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    source = root / "data/annotations/gmdcsa24-recovery-v2/video_reviews.jsonl"
    draft = root / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    events = (
        root / "artifacts/ai-assistance/20261017/development-snapshot/ground_truth_events.jsonl"
    )
    cascade = root / "artifacts/ai-draft-full-1080ti-20261018/full-cascade-vs-ai-draft.json"
    output_dir = root / "artifacts/ai-assistance/20261018-human-confirmation"
    source_rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    draft_rows = [json.loads(line) for line in draft.read_text(encoding="utf-8").splitlines()]
    predictions = json.loads(cascade.read_text(encoding="utf-8"))["rows"]
    event_rows = [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()]
    assert len(source_rows) == 160 and len(draft_rows) == len(predictions) == 123
    assert len(event_rows) == len({row["ground_truth_event_id"] for row in event_rows})
    by_source = {row["video_id"]: row for row in source_rows}
    by_draft = {row["video_id"]: row for row in draft_rows}
    assert len(by_draft) == 123 and {row["video_id"] for row in predictions} == set(by_draft)
    queue = []
    for prediction in predictions:
        video_id = prediction["video_id"]
        row = by_draft[video_id]
        source_row = by_source[video_id]
        assert prediction["expected_fall"] == (row["video_decision"] == "fall")
        assert row["video_decision"] == source_row["video_decision"]
        assert row["review_status"] == source_row["review_status"]
        if prediction["final_predicted_fall"] == prediction["expected_fall"]:
            continue
        queue.append(
            {
                "video_id": video_id,
                "subject_id": row["subject_id"],
                "human_video_decision": row["video_decision"],
                "review_status": row["review_status"],
                "reviewed_at": row["reviewed_at"],
                "system_video_alert": prediction["final_predicted_fall"],
                "disagreement": (
                    "human_not_fall_system_alert"
                    if not prediction["expected_fall"]
                    else "human_fall_system_no_alert"
                ),
            }
        )
    queue.sort(key=lambda row: (row["disagreement"], row["video_id"]))
    path = output_dir / "remaining-video-disagreements.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(queue[0]))
        writer.writeheader()
        writer.writerows(queue)
    chronology = [
        row["video_id"]
        for row in source_rows[:123]
        if row.get("human_review_completed") is True
        and row.get("ai_reviewed_at")
        and row.get("reviewed_at")
        and row["reviewed_at"] < row["ai_reviewed_at"]
    ]
    confirmation = json.loads((output_dir / "confirmation-audit.json").read_text(encoding="utf-8"))
    newly_confirmed_ids = {row["video_id"] for row in confirmation["rows"]}
    assert len(newly_confirmed_ids) == 45
    report = {
        "kind": "POST_USER_CONFIRMATION_VIDEO_REVIEW_STATUS",
        "formal_ground_truth_release": False,
        "scope": "S1-S3 only; original model predictions reused unchanged",
        "source_sha256": sha256(source),
        "development_snapshot_sha256": sha256(draft),
        "development_events_sha256": sha256(events),
        "original_cascade_sha256": sha256(cascade),
        "video_review_status": dict(Counter(row["review_status"] for row in draft_rows)),
        "remaining_video_disagreements": dict(Counter(row["disagreement"] for row in queue)),
        "remaining_video_disagreement_count": len(queue),
        "event_records_with_unconfirmed_boundary": sum(
            row.get("boundary_uncertain") is not False for row in event_rows
        ),
        "review_date_precedes_ai_draft_video_count": len(chronology),
        "newly_confirmed_date_conflict_count": len(newly_confirmed_ids & set(chronology)),
        "review_date_precedes_ai_draft_video_ids": chronology,
        "queue_path": str(path),
    }
    (output_dir / "post-confirmation-status.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
