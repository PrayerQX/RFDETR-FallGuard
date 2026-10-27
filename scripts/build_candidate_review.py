#!/usr/bin/env python3
"""Build a fresh S1-S3 review page from tracked candidates without choosing human labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from fallguard.semantic.requests import candidate_request


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_review_data(
    bundle_path: Path,
    manifest_path: Path,
    dataset_root: Path,
    qwen_path: Path | None,
) -> dict[str, Any]:
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    if bundle.get("status") != "passed" or bundle.get("formal_ground_truth") is not False:
        raise ValueError("review input must be a complete engineering candidate bundle")
    if bundle["source_manifest_sha256"] != sha256(manifest_path):
        raise ValueError("dataset manifest hash mismatch")
    records = {
        row["video_id"]: row
        for row in json.loads(manifest_path.read_text(encoding="utf-8"))["records"]
    }
    selected = {row["video_id"] for row in bundle["videos"]}
    if not selected or any(
        key not in records or records[key]["subject_id"] not in (1, 2, 3) for key in selected
    ):
        raise ValueError("review scope must contain only known S1-S3 development videos")
    bundle_hash = sha256(bundle_path)
    candidate_ids = {row["candidate_id"] for row in bundle["candidates"]}
    if len(candidate_ids) != len(bundle["candidates"]):
        raise ValueError("candidate IDs must be unique")
    qwen: dict[str, dict[str, Any]] = {}
    qwen_hash = None
    if qwen_path is not None:
        report = json.loads(qwen_path.read_text(encoding="utf-8"))
        if (
            report.get("status") != "passed"
            or bundle_hash not in report.get("manifest_sha256", {}).values()
        ):
            raise ValueError(
                "Qwen report must be complete and refer to this exact candidate bundle"
            )
        qwen = {row["candidate_id"]: row for row in report["rows"]}
        if (
            len(qwen) != len(report["rows"])
            or set(qwen) != candidate_ids
            or any(row.get("status") != "passed" for row in report["rows"])
        ):
            raise ValueError("Qwen candidate IDs do not match the bundle")
        qwen_hash = sha256(qwen_path)
    candidates = []
    for index, candidate in enumerate(bundle["candidates"], 1):
        if candidate["video_id"] not in selected:
            raise ValueError("candidate is outside the processed video scope")
        request = candidate_request(candidate)
        model_row = qwen.get(candidate["candidate_id"], {})
        if model_row and model_row.get("image_sha256") != [
            ref.sha256 for ref in request.image_refs
        ]:
            raise ValueError("Qwen input hashes do not match displayed images")
        views = {}
        for view in request.event.keyframes:
            views[view.role.value] = {
                "frame_id": view.frame_id,
                "timestamp_seconds": view.timestamp_seconds,
                "full_frame": view.full_frame.path.resolve().as_uri() if view.full_frame else None,
                "person_crop": view.person_crop.path.resolve().as_uri()
                if view.person_crop
                else None,
            }
        candidates.append(
            {
                "blind_id": f"C{index:03d}",
                "model_variant": bundle["effective_config"]["detector"]["model_variant"],
                "candidate_id": candidate["candidate_id"],
                "video_id": candidate["video_id"],
                "track_id": request.event.track_id,
                "image_urls": views,
                "ai_visual_decision": model_row.get("decision"),
                "ai_reason": model_row.get("assessment", {}).get(
                    "reason", "Local model review not included"
                ),
                "ai_crop_quality": "human review pending",
                "ai_temporal_coverage": "human review pending",
                "ai_possible_ground_truth_event_ids": [],
                "association_basis": (
                    "ByteTrack association only; identity and event match unconfirmed"
                ),
                "same_branch_same_video_candidates": [],
            }
        )
    videos = []
    for video_id in sorted(selected):
        video = (dataset_root / records[video_id]["relative_path"]).resolve()
        if not video.is_relative_to(dataset_root.resolve()) or not video.is_file():
            raise ValueError("source video missing or outside dataset root")
        if sha256(video) != records[video_id]["sha256"]:
            raise ValueError("source video hash does not match the candidate dataset manifest")
        videos.append(
            {
                "video_id": video_id,
                "video_url": video.as_uri(),
                "review_status": "pending",
                "video_decision": None,
                "events": [],
                "notes": "This page does not import or overwrite existing annotation decisions.",
                "evidence_urls": [],
                "audit": {
                    "human_action": (
                        "Watch the complete source video before inspecting model suggestions."
                    )
                },
            }
        )
    return {
        "videos": videos,
        "candidates": candidates,
        "source_video_reviews_sha256": None,
        "source_candidate_manifest_sha256": bundle_hash,
        "source_qwen_sha256": qwen_hash,
        "review_scope_sha256": hashlib.sha256((bundle_hash + str(qwen_hash)).encode()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-manifest", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--qwen-report", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error("choose a fresh output directory to preserve existing notes and reports")
    data = build_review_data(
        args.candidate_manifest, args.manifest, args.dataset_root, args.qwen_report
    )
    template_path = Path(__file__).with_name("review_pack_template.html")
    template = template_path.read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "review.html").write_text(
        template.replace("__REVIEW_DATA__", payload), encoding="utf-8"
    )
    report = {
        "status": "passed",
        "formal_ground_truth": False,
        "annotation_files_read": False,
        "human_decisions_imported": False,
        "human_notes_automatically_applied": False,
        "videos": len(data["videos"]),
        "candidates": len(data["candidates"]),
        "source_candidate_manifest_sha256": data["source_candidate_manifest_sha256"],
        "source_qwen_sha256": data["source_qwen_sha256"],
        "template_sha256": sha256(template_path),
    }
    (args.output_dir / "build-report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report))


if __name__ == "__main__":
    main()
