#!/usr/bin/env python3
"""Preserve and reconcile seven user-reviewed candidates without changing labels."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EXPORT = Path(r"C:\Users\小周\Downloads\human-review-notes (1).jsonl")
RUN = ROOT / "artifacts/full-rerun-1080ti-20261018"
SNAPSHOT = ROOT / "artifacts/ai-assistance/20261017/development-snapshot"
OUTPUT = ROOT / "artifacts/ai-assistance/20261027-candidate-review"
TARGETS = {"F089", "F107", "F108", "F109", "F110", "F157", "F162"}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    html = (RUN / "review-full.html").read_text(encoding="utf-8")
    match = re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S)
    if not match:
        raise ValueError("Review-page data missing")
    review_data = json.loads(match.group(1))
    notes = read_jsonl(EXPORT)
    if any(
        x.get("source_video_reviews_sha256") != review_data["source_video_reviews_sha256"]
        for x in notes
    ):
        raise ValueError("Export was not created against this review page")
    selected = {
        c["candidate_id"]: c for c in review_data["candidates"] if c.get("blind_id") in TARGETS
    }
    if len(selected) != 7 or {c["blind_id"] for c in selected.values()} != TARGETS:
        raise ValueError("Unexpected candidate identity mapping")
    note_list = [
        n
        for n in notes
        if n.get("record_kind") == "candidate" and n.get("candidate_id") in selected
    ]
    note_by_id = {n["candidate_id"]: n for n in note_list}
    if len(note_list) != 7 or set(note_by_id) != set(selected):
        raise ValueError("Expected exactly one note for each of seven candidates")
    manifest_path = RUN / "semantic/semantic-candidate-manifest.json"
    qwen_path = RUN / "qwen/qwen-candidates.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    qwen = json.loads(qwen_path.read_text(encoding="utf-8"))
    manifest_candidates = {c["candidate_id"]: c for c in manifest["candidates"]}
    qwen_rows = {r["candidate_id"]: r for r in qwen["rows"]}
    if qwen.get("manifest_sha256", {}).get("small") != sha(manifest_path):
        raise ValueError("Historical Qwen output does not match its candidate manifest")
    events = {e["video_id"]: e for e in read_jsonl(SNAPSHOT / "ground_truth_events.jsonl")}
    videos = {v["video_id"]: (i, v) for i, v in enumerate(review_data["videos"], 1)}
    rows = []
    for candidate_id, item in sorted(selected.items(), key=lambda pair: pair[1]["blind_id"]):
        note, candidate, inference = (
            note_by_id[candidate_id],
            manifest_candidates[candidate_id],
            qwen_rows[candidate_id],
        )
        video_id = item["video_id"]
        if (
            note["video_id"] != video_id
            or candidate["video_id"] != video_id
            or inference["video_id"] != video_id
        ):
            raise ValueError(f"Candidate/video identity mismatch: {candidate_id}")
        if (
            note.get("reviewer") != "zhou"
            or note.get("watched_full_video") is not True
            or not note.get("reason")
        ):
            raise ValueError(f"Incomplete human note: {candidate_id}")
        images = candidate["images"]
        frame_ids = [images[role]["frame_id"] for role in ("before", "during", "after")]
        hashes = [
            (images[role].get("person_crop") or images[role]["full_frame"])["sha256"]
            for role in ("before", "during", "after")
        ]
        if hashes != inference["image_sha256"]:
            raise ValueError(f"Qwen image hash mismatch: {candidate_id}")
        gt = events[video_id]
        if any(gt["start_frame"] <= frame < gt["end_frame_exclusive"] for frame in frame_ids):
            raise ValueError(f"An image unexpectedly overlaps the confirmed event: {candidate_id}")
        rows.append(
            {
                "blind_id": item["blind_id"],
                "video_number": videos[video_id][0],
                "video_id": video_id,
                "candidate_id": candidate_id,
                "frames": frame_ids,
                "existing_confirmed_interval_half_open": [
                    gt["start_frame"],
                    gt["end_frame_exclusive"],
                ],
                "exported_note_start_frame": note.get("start_frame"),
                "exported_note_end_frame_exclusive": note.get("end_frame_exclusive"),
                "exported_decision": note.get("decision"),
                "exported_reason": note["reason"],
                "reviewer": note["reviewer"],
                "recorded_at": note.get("recorded_at"),
                "qwen_decision": inference.get("decision"),
                "qwen_image_sha256": hashes,
                "semantic_candidate_label_status": (
                    "needs_clarification_decision_fall_but_reason_insufficient_evidence"
                ),
            }
        )
    OUTPUT.mkdir(parents=True)
    shutil.copy2(EXPORT, OUTPUT / "human-review-notes.export.jsonl")
    result = {
        "kind": "HUMAN_CANDIDATE_REVIEW_RECONCILIATION",
        "formal_ground_truth": False,
        "notes_source_sha256": sha(EXPORT),
        "review_page_sha256": sha(RUN / "review-full.html"),
        "candidate_manifest_sha256": sha(manifest_path),
        "qwen_sha256": sha(qwen_path),
        "source_video_reviews_sha256": review_data["source_video_reviews_sha256"],
        "provenance_limit": (
            "Page export binds to video reviews; candidate and Qwen hashes were verified "
            "separately against the historical run, not encoded in the export."
        ),
        "human_notes_preserved_verbatim": True,
        "annotations_modified": False,
        "records": rows,
    }
    (OUTPUT / "candidate-reconciliation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "records": len(rows),
                "output": str(OUTPUT),
                "blind_ids": [r["blind_id"] for r in rows],
            }
        )
    )


if __name__ == "__main__":
    main()
