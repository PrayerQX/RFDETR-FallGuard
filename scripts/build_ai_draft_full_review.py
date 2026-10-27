#!/usr/bin/env python3
"""Build a local 123-video/176-candidate review workbench from the full draft pass."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from validate_1080ti import sha256


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-root",
        type=Path,
        default=root / "artifacts/ai-draft-full-1080ti-20261018",
    )
    args = parser.parse_args()
    draft_dir = root / "artifacts/ai-assistance/20261017/development-snapshot"
    draft_path = draft_dir / "video_reviews.jsonl"
    videos = read_jsonl(draft_path)
    events = read_jsonl(draft_dir / "ground_truth_events.jsonl")
    bundle = json.loads(
        (args.bundle_root / "semantic/semantic-candidate-manifest.json").read_text(encoding="utf-8")
    )
    qwen = json.loads((args.bundle_root / "qwen/qwen-candidates.json").read_text(encoding="utf-8"))
    cascade = json.loads(
        (args.bundle_root / "full-cascade-vs-ai-draft.json").read_text(encoding="utf-8")
    )
    assert len(videos) == 123 and len(bundle["candidates"]) == len(qwen["rows"]) == 176
    assert qwen["status"] == "passed" and cascade["formal_ground_truth"] is False
    assert {row["subject_id"] for row in videos} == {1, 2, 3}
    qwen_by_id = {row["candidate_id"]: row for row in qwen["rows"]}
    cascade_by_video = {row["video_id"]: row for row in cascade["rows"]}
    candidates_by_video = defaultdict(list)
    event_by_video = defaultdict(list)
    for row in events:
        event_by_video[row["video_id"]].append(row)
    ui_candidates = []
    for index, candidate in enumerate(bundle["candidates"], start=1):
        qwen_row = qwen_by_id[candidate["candidate_id"]]
        candidates_by_video[candidate["video_id"]].append(candidate)
        images = candidate["images"]
        image_urls = {
            role: {
                "full_frame": Path(images[role]["full_frame"]["path"]).as_uri(),
                "person_crop": (
                    Path(images[role]["person_crop"]["path"]).as_uri()
                    if images[role]["person_crop"]
                    else None
                ),
            }
            for role in ("before", "during", "after")
        }
        ui_candidates.append(
            {
                "blind_id": f"F{index:03d}",
                "model_variant": "small",
                "candidate_id": candidate["candidate_id"],
                "video_id": candidate["video_id"],
                "image_urls": image_urls,
                "ai_visual_decision": qwen_row["decision"],
                "ai_crop_quality": "not independently reviewed",
                "ai_temporal_coverage": "not independently reviewed",
                "ai_reason": "Qwen3.5-4B: " + qwen_row["assessment"]["reason"],
                "ai_possible_ground_truth_event_ids": [],
                "association_basis": "same video only; person/event match unconfirmed",
                "same_branch_same_video_candidates": [],
            }
        )
    ui_videos = []
    for row in videos:
        video_id = row["video_id"]
        predicted = cascade_by_video[video_id]
        fulls = [
            candidate["images"]["during"]["full_frame"]["path"]
            for candidate in candidates_by_video[video_id]
        ]
        action = (
            "先独立看完整视频, 再核对 AI 草稿和 Qwen; 最终视频判断与草稿不一致。"
            if predicted["expected_fall"] != predicted["final_predicted_fall"]
            else "先独立看完整视频, 再核对 AI 草稿和 Qwen。"
        )
        if row["review_status"] == "needs_adjudication":
            action += " 草稿状态为 needs_adjudication, 必须裁决。"
        ui_videos.append(
            {
                "video_id": video_id,
                "video_url": Path(row["video_path"]).as_uri(),
                "review_status": row["review_status"],
                "video_decision": row["video_decision"],
                "notes": row.get("notes"),
                "events": event_by_video[video_id],
                "evidence_urls": [Path(path).as_uri() for path in fulls],
                "audit": {"human_action": action},
            }
        )
    assert len(ui_videos) == 123 and len(ui_candidates) == 176
    payload = json.dumps(
        {
            "videos": ui_videos,
            "candidates": ui_candidates,
            "source_video_reviews_sha256": sha256(draft_path),
        },
        ensure_ascii=False,
    ).replace("<", "\\u003c")
    template = (root / "scripts/review_pack_template.html").read_text(encoding="utf-8")
    template = template.replace("S1\u2013S3 全视频与30条候选", "S1\u2013S3 全视频与176条候选")
    template = template.replace(
        "`候选 ${row.blind_id} / 30`", "`候选 ${row.blind_id} / ${data.candidates.length}`"
    )
    template = template.replace("AI建议需复核", "Qwen建议需复核")
    template = template.replace("完成独立判断后展开AI建议", "完成独立判断后展开Qwen建议")
    template = template.replace(
        "const storage='fallguard-review-v1-'", "const storage='fallguard-full-qwen-review-v1-'"
    )
    output = args.bundle_root / "review-full.html"
    output.write_text(template.replace("__REVIEW_DATA__", payload), encoding="utf-8")
    print(json.dumps({"output": str(output), "videos": 123, "candidates": 176}, ensure_ascii=False))


if __name__ == "__main__":
    main()
