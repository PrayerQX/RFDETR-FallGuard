#!/usr/bin/env python3
# ruff: noqa: RUF001
"""Import the 16-video human review into the S1-S3 development snapshot.

The browser export contains unrelated/incomplete rows; this script deliberately
accepts only the 15 complete target notes plus the separately confirmed ADL/14.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from fallguard.evaluation.annotations import audit_annotations, read_jsonl, sha256

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "artifacts/ai-assistance/20261017/development-snapshot"
EXPORT = Path(r"C:\Users\小周\Downloads\human-review-notes.jsonl")
OUTPUT = ROOT / "artifacts/ai-assistance/20261022-sixteen-review"
SOURCE_HASH = "032fd7dd8d211cd4b39f1421865d5d5f6b0296226b7e8d939b64be5622ebe5b1"
REVIEW_DATE = "2026-10-22"
TARGETS = {
    "subject-1/fall/06",
    "subject-2/adl/13",
    "subject-2/adl/15",
    "subject-2/adl/19",
    "subject-2/fall/03",
    "subject-2/fall/08",
    "subject-2/fall/15",
    "subject-2/fall/16",
    "subject-2/fall/17",
    "subject-2/fall/25",
    "subject-3/adl/13",
    "subject-3/adl/14",
    "subject-3/fall/06",
    "subject-3/fall/09",
    "subject-3/fall/10",
    "subject-3/fall/13",
}
CHANGED_EVENTS = {
    "subject-2/fall/03": (0, 29),
    "subject-3/fall/06": (0, 25),
    "subject-3/fall/09": (100, 126),
    "subject-3/fall/10": (49, 56),
    "subject-3/fall/13": (43, 63),
}
FILES = ("video_reviews.jsonl", "ground_truth_events.jsonl", "uncertain_segments.jsonl")


def load_lines(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines, [json.loads(line) for line in lines]


def replace_line(lines: list[str], index: int, row: dict[str, Any]) -> None:
    lines[index] = json.dumps(row, ensure_ascii=False)


def write_atomic(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {OUTPUT}")
    paths = {name: SNAPSHOT / name for name in FILES}
    before = {name: path.read_bytes() for name, path in paths.items()}
    if hashlib.sha256(before["video_reviews.jsonl"]).hexdigest() != SOURCE_HASH:
        raise ValueError("Video-review snapshot changed since the browser export")
    if not EXPORT.exists():
        raise FileNotFoundError(EXPORT)
    export_rows = read_jsonl(EXPORT)
    if any(row.get("source_video_reviews_sha256") != SOURCE_HASH for row in export_rows):
        raise ValueError("Browser export contains a different source snapshot")
    selected = {
        row["video_id"]: row
        for row in export_rows
        if row.get("record_kind") == "video"
        and row.get("video_id") in TARGETS - {"subject-3/adl/14"}
    }
    if len(selected) != 15 or set(selected) != TARGETS - {"subject-3/adl/14"}:
        raise ValueError("Expected exactly 15 unique exported target video notes")
    for video_id, note in selected.items():
        if (
            note.get("reviewer") != "zhou"
            or note.get("watched_full_video") is not True
            or note.get("decision") not in ("fall", "not_fall")
            or not str(note.get("reason") or "").strip()
        ):
            raise ValueError(f"Incomplete human video review: {video_id}")
        if video_id in CHANGED_EVENTS:
            if (note.get("start_frame"), note.get("end_frame_exclusive")) != CHANGED_EVENTS[
                video_id
            ]:
                raise ValueError(f"Unexpected event boundary: {video_id}")
        elif note.get("decision") == "not_fall" and (
            note.get("start_frame") is not None or note.get("end_frame_exclusive") is not None
        ):
            raise ValueError(f"Negative video has an event boundary: {video_id}")

    manifest = json.loads(
        (ROOT / "data/processed/gmdcsa24/manifest.json").read_text(encoding="utf-8")
    )["records"]
    video_lines, videos = load_lines(paths["video_reviews.jsonl"])
    event_lines, events = load_lines(paths["ground_truth_events.jsonl"])
    uncertain_lines, uncertain = load_lines(paths["uncertain_segments.jsonl"])
    original_audit = audit_annotations(videos, events, manifest, uncertain)
    video_index = {row["video_id"]: index for index, row in enumerate(videos)}
    if len(video_index) != 123 or not set(video_index) >= TARGETS:
        raise ValueError("Development video set is incomplete or duplicated")
    for video_id in TARGETS:
        video = videos[video_index[video_id]]
        if video_id == "subject-3/adl/14":
            if (
                video.get("video_decision") != "not_fall"
                or video.get("review_status") != "reviewed"
                or video.get("watched_full_video") is not True
            ):
                raise ValueError("The separately confirmed ADL/14 no longer matches its old record")
            continue
        note = selected[video_id]
        if video.get("video_decision") != note["decision"]:
            raise ValueError(f"Human decision differs from existing video label: {video_id}")
        if note["decision"] == "fall" and not (
            0 <= note["start_frame"] < note["end_frame_exclusive"] <= video["total_frames"]
        ):
            raise ValueError(f"Invalid human interval: {video_id}")
        if video_id in CHANGED_EVENTS:
            # Preserve the earlier human review date for the previously confirmed 45 ADL videos.
            video["notes"] = (
                f"2026-10-22 人工复核：{note['reason']} "
                f"事件区间[{note['start_frame']},{note['end_frame_exclusive']})（0基帧，右开）。"
            )
            video["reviewed_at"] = REVIEW_DATE
            if video_id == "subject-3/fall/10":
                segments = video.get("uncertain_segments", [])
                if len(segments) != 1 or segments[0].get("review_status") != "needs_adjudication":
                    raise ValueError("S3/Fall/10 embedded uncertainty changed")
                segments[0]["review_status"] = "resolved"
                segments[0]["resolution"] = "human_confirmed_fall"
                segments[0]["resolved_event_id"] = video_id + "#gt-1"
                segments[0]["reviewer"] = "zhou"
                segments[0]["reviewed_at"] = REVIEW_DATE
            replace_line(video_lines, video_index[video_id], video)

    event_index = {row["video_id"]: index for index, row in enumerate(events)}
    if "subject-3/fall/10" in event_index:
        raise ValueError("S3/Fall/10 already has an event record")
    for video_id, (start, end) in CHANGED_EVENTS.items():
        note = selected[video_id]
        if video_id == "subject-3/fall/10":
            video = videos[video_index[video_id]]
            event = {
                "ground_truth_event_id": video_id + "#gt-1",
                "video_id": video_id,
                "person_local_id": "person-1",
                "start_frame": start,
                "end_frame_exclusive": end,
                "onset_observable": True,
                "boundary_uncertain": False,
                "onset_min_frame": None,
                "onset_max_frame": None,
                "left_censored": False,
                "right_censored": False,
                "reviewer": "zhou",
                "reviewed_at": REVIEW_DATE,
                "rule_version": video["rule_version"],
                "review_status": "reviewed",
                "annotation_provenance": "AI_ASSISTED_DRAFT",
                "ai_reviewer": video.get("ai_reviewer"),
                "ai_reviewed_at": video.get("ai_reviewed_at"),
                "ai_suggested_start_frame": video.get("ai_suggested_start_frame"),
                "ai_suggested_end_frame_exclusive": video.get("ai_suggested_end_frame_exclusive"),
                "human_review_completed": True,
                "notes": f"2026-10-22 人工复核：{note['reason']} 区间[{start},{end})。",
                "evidence_files": video.get("evidence_files", []),
            }
            # Insert in video order, retaining byte-identical unrelated lines.
            insert_at = next(i for i, row in enumerate(events) if row["video_id"] > video_id)
            event_lines.insert(insert_at, json.dumps(event, ensure_ascii=False))
            events.insert(insert_at, event)
            continue
        if video_id not in event_index:
            raise ValueError(f"Missing existing event: {video_id}")
        index = next(i for i, row in enumerate(events) if row["video_id"] == video_id)
        event = events[index]
        if event.get("ground_truth_event_id") != video_id + "#gt-1":
            raise ValueError(f"Unexpected event ID: {video_id}")
        event["start_frame"] = start
        event["end_frame_exclusive"] = end
        event["boundary_uncertain"] = False
        event["reviewer"] = "zhou"
        event["reviewed_at"] = REVIEW_DATE
        event["review_status"] = "reviewed"
        event["human_review_completed"] = True
        event["onset_observable"] = start != 0 or video_id not in (
            "subject-2/fall/03",
            "subject-3/fall/06",
        )
        event["left_censored"] = not event["onset_observable"]
        event["right_censored"] = False
        event["notes"] = f"2026-10-22 人工复核：{note['reason']} 区间[{start},{end})。" + (
            " 片头已在动作中，真实起点不可见；0仅为片内下界。" if event["left_censored"] else ""
        )
        replace_line(event_lines, index, event)

    s3_index = [i for i, row in enumerate(uncertain) if row.get("video_id") == "subject-3/fall/10"]
    if len(s3_index) != 1 or uncertain[s3_index[0]].get("review_status") != "needs_adjudication":
        raise ValueError("S3/Fall/10 uncertain segment is missing or changed")
    segment = uncertain[s3_index[0]]
    segment["review_status"] = "resolved"
    segment["resolution"] = "human_confirmed_fall"
    segment["resolved_event_id"] = "subject-3/fall/10#gt-1"
    segment["reviewer"] = "zhou"
    segment["reviewed_at"] = REVIEW_DATE
    replace_line(uncertain_lines, s3_index[0], segment)

    after = {
        "video_reviews.jsonl": ("\n".join(video_lines) + "\n").encode("utf-8"),
        "ground_truth_events.jsonl": ("\n".join(event_lines) + "\n").encode("utf-8"),
        "uncertain_segments.jsonl": ("\n".join(uncertain_lines) + "\n").encode("utf-8"),
    }
    if [len(video_lines), len(event_lines), len(uncertain_lines)] != [123, 60, 3]:
        raise ValueError("Unexpected output record counts")
    new_audit = audit_annotations(videos, events, manifest, uncertain)
    structural = {
        "duplicate_video_id",
        "invalid_or_duplicate_event_id",
        "orphan_or_outside_event",
        "confirmed_count_mismatch",
        "event_count_mismatch",
        "fall_without_event",
        "negative_with_events",
    }
    before_issues: Counter[str] = Counter(original_audit["issues_by_code"])
    after_issues: Counter[str] = Counter(new_audit["issues_by_code"])
    if any(after_issues[code] > before_issues[code] for code in structural):
        raise ValueError("Annotation structural audit regressed")
    OUTPUT.mkdir(parents=True)
    shutil.copy2(EXPORT, OUTPUT / "human-review-notes.export.jsonl")
    for name in FILES:
        (OUTPUT / (name + ".before")).write_bytes(before[name])
    for name, path in paths.items():
        write_atomic(path, after[name])
        if path.read_bytes() != after[name]:
            raise AssertionError(f"Post-write verification failed: {name}")
    audit = {
        "scope": "16 disagreement videos; 15 complete browser video notes plus confirmed S3/ADL/14",
        "imported_export_video_ids": sorted(selected),
        "separately_confirmed_video_id": "subject-3/adl/14",
        "ignored_export_rows": [
            {"record_kind": row.get("record_kind"), "video_id": row.get("video_id")}
            for row in export_rows
            if row.get("record_kind") != "video" or row.get("video_id") not in selected
        ],
        "event_changes": {
            key: {"start_frame": start, "end_frame_exclusive": end}
            for key, (start, end) in CHANGED_EVENTS.items()
        },
        "file_hashes": {
            name: {"before": hashlib.sha256(before[name]).hexdigest(), "after": sha256(paths[name])}
            for name in FILES
        },
        "issues_before": dict(before_issues),
        "issues_after": dict(after_issues),
        "formal_ground_truth": False,
    }
    (OUTPUT / "import-audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "updated_events": sorted(CHANGED_EVENTS),
                "audit": str(OUTPUT / "import-audit.json"),
                "issues_before": dict(before_issues),
                "issues_after": dict(after_issues),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
