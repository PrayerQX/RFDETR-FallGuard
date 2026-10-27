"""Audit human annotation records without promoting AI drafts to ground truth."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

Row = dict[str, Any]


def read_jsonl(path: Path) -> list[Row]:
    rows: list[Row] = []
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{number}: expected a JSON object")
        rows.append(value)
    return rows


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def human_confirmed(row: Row, *, video: bool = False) -> bool:
    if not row.get("reviewer") or not row.get("reviewed_at"):
        return False
    if row.get("human_review_completed") is False:
        return False
    if (
        row.get("annotation_provenance") == "AI_ASSISTED_DRAFT"
        and row.get("human_review_completed") is not True
    ):
        return False
    if video:
        return row.get("review_status") == "reviewed" and row.get("watched_full_video") is True
    return bool(row.get("review_status", "reviewed") == "reviewed")


def valid_frame_interval(start: Any, end: Any, frames: int) -> bool:
    return (
        type(start) is int
        and type(end) is int
        and type(frames) is int
        and 0 <= start < end <= frames
    )


def event_blockers(event: Row, video: Row) -> list[str]:
    reasons = []
    if not human_confirmed(event):
        reasons.append("event_not_human_confirmed")
    if event.get("boundary_uncertain") is not False:
        reasons.append("boundary_unconfirmed")
    if not valid_frame_interval(
        event.get("start_frame"), event.get("end_frame_exclusive"), video["total_frames"]
    ):
        reasons.append("missing_or_invalid_interval")
    if event.get("onset_observable") is not True:
        reasons.append("onset_not_observable")
    if event.get("left_censored") is not False or event.get("right_censored") is not False:
        reasons.append("censoring_unconfirmed_or_present")
    if not event.get("person_local_id"):
        reasons.append("missing_person_id")
    if event.get("rule_version") != video.get("rule_version"):
        reasons.append("event_rule_mismatch")
    return reasons


def audit_annotations(
    videos: list[Row], events: list[Row], manifest: list[Row], uncertain: list[Row] | None = None
) -> Row:
    """S1--S3 only. Out-of-scope records are reported, never used in scoring."""
    expected = {r["video_id"]: r for r in manifest if r["subject_id"] in (1, 2, 3)}
    issues: list[Row] = []

    def issue(code: str, target: str, detail: str) -> None:
        issues.append({"code": code, "video_id": target, "detail": detail})

    counts = Counter(r.get("video_id") for r in videos)
    for key, count in counts.items():
        if count > 1:
            issue("duplicate_video_id", str(key), str(count))
    by_video = {r["video_id"]: r for r in videos if r.get("video_id") in expected}
    outside = [r.get("video_id") for r in videos if r.get("video_id") not in expected]
    for key in outside:
        issue("outside_development_scope", str(key), "Excluded from S1-S3 work pack")
    for key in sorted(set(expected) - set(by_video)):
        issue("missing_video_record", key, "Expected by source manifest")
    event_counts = Counter(r.get("ground_truth_event_id") for r in events)
    for key, count in event_counts.items():
        if not key or count > 1:
            issue("invalid_or_duplicate_event_id", str(key), str(count))
    grouped: dict[str, list[Row]] = defaultdict(list)
    for event in events:
        key = event.get("video_id", "")
        if key not in by_video:
            issue("orphan_or_outside_event", key, str(event.get("ground_truth_event_id")))
            continue
        grouped[key].append(event)
        for reason in event_blockers(event, by_video[key]):
            issue(reason, key, str(event.get("ground_truth_event_id")))
    unresolved: set[str] = set()
    for segment in uncertain or []:
        if segment.get("video_id") not in expected:
            issue("outside_uncertain_segment", str(segment.get("video_id")), "Outside scope")
        elif segment.get("review_status") != "resolved":
            unresolved.add(segment["video_id"])
    queue = []
    for key, row in sorted(by_video.items()):
        source = expected[key]
        if row.get("subject_id") != source["subject_id"]:
            issue("subject_mismatch", key, "Does not match source manifest")
        if row.get("total_frames") != source["frames"]:
            issue("frame_count_mismatch", key, "Does not match source manifest")
        if row.get("relative_path") != source["relative_path"]:
            issue("source_path_mismatch", key, "Does not match source manifest")
        for field in ("fps", "duration_seconds"):
            value = row.get(field)
            if (
                not isinstance(value, (float, int))
                or isinstance(value, bool)
                or not math.isfinite(value)
                or value <= 0
                or (field in source and not math.isclose(value, source[field], rel_tol=1e-6))
            ):
                issue("timing_metadata_mismatch", key, field)
        if not human_confirmed(row, video=True):
            issue("video_not_human_confirmed", key, "Full viewing / reviewer / date required")
        if (
            row.get("human_review_completed") is True
            and row.get("ai_reviewed_at")
            and row.get("reviewed_at")
            and str(row["reviewed_at"])[:10] < str(row["ai_reviewed_at"])[:10]
        ):
            issue(
                "review_date_precedes_ai_draft",
                key,
                "Confirm whether the recorded human review covers the later AI draft",
            )
        if "draft" in str(row.get("rule_version", "")).lower() or not row.get("rule_version"):
            issue("rule_not_frozen", key, str(row.get("rule_version")))
        if row.get("video_decision") not in ("fall", "not_fall"):
            issue("video_decision_unresolved", key, str(row.get("video_decision")))
        local_events = grouped[key]
        if row.get("confirmed_event_count") != len(local_events):
            issue(
                "confirmed_count_mismatch",
                key,
                f"record={row.get('confirmed_event_count')}, rows={len(local_events)}",
            )
        if row.get("event_count") != len(local_events):
            issue(
                "event_count_mismatch",
                key,
                f"record={row.get('event_count')}, rows={len(local_events)}",
            )
        if row.get("video_decision") == "fall" and not local_events:
            issue("fall_without_event", key, "Video says fall but has no event record")
        if row.get("video_decision") == "not_fall" and local_events:
            issue("negative_with_events", key, "Video says not_fall but has events")
        embedded = row.get("uncertain_segments", [])
        if key in unresolved or any(s.get("review_status") != "resolved" for s in embedded):
            issue("unresolved_segment", key, "Requires an explicit disposition")
        if "\ufffd" in json.dumps(row, ensure_ascii=False):
            issue("damaged_text", key, "Unicode replacement characters already present in source")
        row_issues = sorted({i["code"] for i in issues if i["video_id"] == key})
        if row.get("scoreable_event_main") is True and row_issues:
            issue("scoreable_flag_conflict", key, ", ".join(row_issues))
            row_issues.append("scoreable_flag_conflict")
        queue.append(
            {
                "video_id": key,
                "subject_id": row["subject_id"],
                "recorded_status": row.get("review_status"),
                "human_confirmed_record": human_confirmed(row, video=True),
                "ai_draft_available": bool(row.get("ai_reviewer")),
                "event_rows": len(local_events),
                "issues": row_issues,
                "needs_content_review": any(
                    c not in ("rule_not_frozen", "scoreable_flag_conflict") for c in row_issues
                ),
            }
        )
    return {
        "scope": "S1-S3",
        "expected_videos": len(expected),
        "development_video_records": len(by_video),
        "outside_video_records": outside,
        "recorded_review_status": dict(Counter(r.get("review_status") for r in by_video.values())),
        "human_confirmed_video_records": sum(
            human_confirmed(r, video=True) for r in by_video.values()
        ),
        "development_event_records": sum(len(v) for v in grouped.values()),
        "issues_by_code": dict(Counter(i["code"] for i in issues)),
        "formal_ground_truth": False,
        "issues": issues,
        "video_queue": queue,
    }


def require_reviewed_release(
    directory: Path, manifest: list[Row], release: Row
) -> tuple[list[Row], list[Row], list[str]]:
    """Require a human-signed, hash-bound release and explicit whole-video exclusions."""
    if release.get("status") != "approved" or not all(
        release.get(k) for k in ("signed_by", "signed_at", "label_version", "rule_version")
    ):
        raise ValueError("Human-approved release, signer, date and versions are required")
    if "draft" in release["rule_version"].lower():
        raise ValueError("Draft annotation rules cannot be released")
    for name in (
        "video_reviews.jsonl",
        "ground_truth_events.jsonl",
        "uncertain_segments.jsonl",
        "annotation_rules.md",
    ):
        if release.get("sha256", {}).get(name) != sha256(directory / name):
            raise ValueError(f"Release hash missing or stale: {name}")
    videos = read_jsonl(directory / "video_reviews.jsonl")
    events = read_jsonl(directory / "ground_truth_events.jsonl")
    uncertain = read_jsonl(directory / "uncertain_segments.jsonl")
    audit = audit_annotations(videos, events, manifest, uncertain)
    structural = {
        "duplicate_video_id",
        "missing_video_record",
        "invalid_or_duplicate_event_id",
        "orphan_or_outside_event",
        "outside_development_scope",
        "outside_uncertain_segment",
    }
    if any(i["code"] in structural for i in audit["issues"]):
        raise ValueError("Structural annotation errors or out-of-scope records remain")
    included = release.get("included_video_ids", [])
    excluded = release.get("excluded_videos", {})
    expected = {r["video_id"] for r in manifest if r["subject_id"] in (1, 2, 3)}
    if len(included) != len(set(included)) or not included:
        raise ValueError("Included video IDs must be nonempty and unique")
    if set(included) & set(excluded) or set(included) | set(excluded) != expected:
        raise ValueError("Included and excluded videos must partition the entire development scope")
    if any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values()):
        raise ValueError("Every exclusion requires a reason")
    problems = [i for i in audit["issues"] if i["video_id"] in included]
    if problems:
        raise ValueError(f"Included videos still require review: {problems[:5]}")
    selected = [r for r in videos if r["video_id"] in included]
    if any(
        r.get("rule_version") != release["rule_version"]
        or r.get("scoreable_event_main") is not True
        for r in selected
    ):
        raise ValueError("Included videos must use the released rule and be explicitly scoreable")
    selected_events = [r for r in events if r["video_id"] in included]
    return selected, selected_events, sorted(excluded)
