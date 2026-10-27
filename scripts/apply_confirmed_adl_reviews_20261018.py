#!/usr/bin/env python3
"""Record the user's confirmation of 45 S2/S3 ADL video labels with backups."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

TARGET_LINES = (*range(33, 56), *range(81, 103))
CONFIRMED_FIELDS = {
    "reviewed_at": "2026-09-29",  # Explicitly requested by the user.
    "watched_full_video": True,
    "video_decision": "not_fall",
    "review_status": "reviewed",
    "event_count": 0,
    "confirmed_event_count": 0,
    "scoreable_event_main": True,
    "exclusion_reason": None,
}


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def prepared_change(path: Path, expected_lines: int) -> tuple[bytes, bytes, list[dict[str, Any]]]:
    before = path.read_bytes()
    lines = before.splitlines(keepends=True)
    if len(lines) != expected_lines:
        raise ValueError(f"{path}: expected {expected_lines} rows, got {len(lines)}")
    changes = []
    for number in TARGET_LINES:
        raw = lines[number - 1]
        newline = b"\r\n" if raw.endswith(b"\r\n") else b"\n"
        row = json.loads(raw)
        subject = 2 if number < 81 else 3
        ordinal = number - (32 if subject == 2 else 80)
        if row["video_id"] != f"subject-{subject}/adl/{ordinal:02d}":
            raise ValueError(f"{path}:{number}: unexpected video_id {row['video_id']}")
        if row.get("review_status") != "needs_adjudication":
            raise ValueError(f"{path}:{number}: status changed before confirmation")
        if row.get("video_decision") != "not_fall" or row.get("event_count") != 0:
            raise ValueError(f"{path}:{number}: existing decision/count differs")
        changes.append(
            {
                "line": number,
                "video_id": row["video_id"],
                "before": {key: row.get(key) for key in CONFIRMED_FIELDS},
                "ai_reviewed_at": row.get("ai_reviewed_at"),
            }
        )
        row.update(CONFIRMED_FIELDS)
        lines[number - 1] = json.dumps(row, ensure_ascii=False).encode("utf-8") + newline
    after = b"".join(lines)
    if len(changes) != 45:
        raise AssertionError("expected exactly 45 confirmations")
    return before, after, changes


def replace_atomic(path: Path, payload: bytes) -> None:
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix="review-confirm-", delete=False
    ) as out:
        temporary = Path(out.name)
        out.write(payload)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    files = {
        "source": (root / "data/annotations/gmdcsa24-recovery-v2/video_reviews.jsonl", 160),
        "development_snapshot": (
            root / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl",
            123,
        ),
    }
    prepared = {
        name: (path, *prepared_change(path, count)) for name, (path, count) in files.items()
    }
    ids = [[item["video_id"] for item in data[3]] for data in prepared.values()]
    if ids[0] != ids[1]:
        raise ValueError("source and snapshot target video IDs do not match")

    audit_dir = root / "artifacts/ai-assistance/20261018-human-confirmation"
    audit_dir.mkdir(parents=True, exist_ok=True)
    audit: dict[str, Any] = {
        "kind": "USER_REPORTED_HUMAN_VIDEO_CONFIRMATION",
        "scope": "S2/S3 ADL, 45 S1-S3 development videos only",
        "confirmation_count": 45,
        "requested_values": CONFIRMED_FIELDS,
        "date_note": "Only the eight user-specified fields are changed; date kept as requested.",
        "files": {},
        "rows": prepared["source"][3],
    }
    for name, (path, before, after, _) in prepared.items():
        backup = audit_dir / f"{name}.before.jsonl"
        if backup.exists():
            raise FileExistsError(f"backup already exists: {backup}")
        backup.write_bytes(before)
        audit["files"][name] = {
            "path": str(path),
            "backup": str(backup),
            "before_sha256": sha256(before),
            "after_sha256": sha256(after),
        }
    for path, _, after, _ in prepared.values():
        replace_atomic(path, after)
    for name, (path, _, after, _) in prepared.items():
        if path.read_bytes() != after:
            raise AssertionError(f"post-write verification failed: {name}")
    output = audit_dir / "confirmation-audit.json"
    output.write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"updated": list(files), "rows": 45, "audit": str(output)}))


if __name__ == "__main__":
    main()
