#!/usr/bin/env python3
"""Replay cached Small detections through fixed temporal configurations on S1-S3."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from validate_1080ti import sha256, write_json

from fallguard.config import load_config
from fallguard.factory import build_pipeline
from fallguard.implementation_fingerprint import execution_fingerprint, require_matching_execution
from fallguard.schemas import Detection
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.video import VideoReader


def score(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    tp = sum(row["draft_fall"] and row[field] for row in rows)
    fp = sum(not row["draft_fall"] and row[field] for row in rows)
    fn = sum(row["draft_fall"] and not row[field] for row in rows)
    tn = sum(not row["draft_fall"] and not row[field] for row in rows)
    return {
        "videos": len(rows),
        "draft_fall_with_signal": tp,
        "draft_no_fall_with_signal": fp,
        "draft_fall_without_signal": fn,
        "draft_no_fall_without_signal": tn,
        "draft_fall_coverage": tp / (tp + fn) if tp + fn else None,
        "draft_no_fall_without_signal_fraction": tn / (tn + fp) if tn + fp else None,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=root / "artifacts/ai-draft-full-1080ti-20261018/draft-manifest.json",
    )
    parser.add_argument("--batch", type=Path, default=root / "artifacts/batch-1080ti-20261018")
    parser.add_argument(
        "--config",
        type=Path,
        default=root / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=root
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d",
    )
    parser.add_argument(
        "--output", type=Path, default=root / "artifacts/ai-draft-full-1080ti-20261018"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    records = manifest["records"]
    assert manifest["formal_ground_truth"] is False
    assert len(records) == 123 and {r["subject_id"] for r in records} == {1, 2, 3}
    config = load_config(args.config)
    baseline = config.model_copy(deep=True)
    baseline.temporal = baseline.temporal.model_copy(
        update={
            "candidate_on_lying_posture": False,
            "confirm_on_falling_posture": False,
            "confirm_on_lying_posture": False,
        }
    )
    configs = {"high_recall": config, "no_immediate_posture_confirmation": baseline}
    cached_batch = json.loads((args.batch / "report.json").read_text(encoding="utf-8"))
    assert cached_batch["status"] == "passed" and cached_batch["config_sha256"] == sha256(
        args.config
    )
    report_path = args.output / "temporal-ablation.json"
    previous = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    fingerprint = execution_fingerprint(root, Path(__file__))
    if previous:
        require_matching_execution(previous, fingerprint)
        assert previous["manifest_sha256"] == sha256(args.manifest)
        assert previous["batch_report_sha256"] == sha256(args.batch / "report.json")
    completed = {row["video_id"]: row for row in previous.get("rows", [])}
    report: dict[str, Any] = {
        "status": "running",
        "evaluation_kind": "CACHED_DETECTION_TEMPORAL_ABLATION_VS_AI_DRAFT",
        "formal_ground_truth": False,
        "execution_fingerprint": fingerprint,
        "manifest_sha256": sha256(args.manifest),
        "batch_report_sha256": sha256(args.batch / "report.json"),
        "config_sha256": sha256(args.config),
        "ablation": {
            "changed_flags": [
                "candidate_on_lying_posture",
                "confirm_on_falling_posture",
                "confirm_on_lying_posture",
            ],
            "reuses_exact_cached_detector_outputs": True,
            "replays_ByteTrack_and_temporal_state_machine": True,
        },
        "rows": [],
    }
    dummy = np.zeros((1, 1, 3), dtype=np.uint8)
    started = time.perf_counter()
    for index, record in enumerate(records, start=1):
        video_id = record["video_id"]
        if video_id in completed:
            report["rows"].append(completed[video_id])
            continue
        paths = {
            name: build_pipeline(
                variant,
                with_real_frontend=False,
                ablation_mode="temporal",
            )
            for name, variant in configs.items()
        }
        trackers = {name: ByteTrackAdapter(variant.tracking) for name, variant in configs.items()}
        for tracker in trackers.values():
            tracker.load()
        raw_fall_or_lying = raw_fallen = tracked_fall_or_lying = False
        frames = 0
        detections_path = args.batch / "detections" / f"{video_id}.jsonl"
        video_path = args.dataset_root / record["relative_path"]
        with (
            VideoReader(video_path, source_id=video_id, session_id="batch-1080ti") as reader,
            detections_path.open(encoding="utf-8") as source,
        ):
            for packet in reader.frames():
                line = source.readline()
                assert line, (video_id, packet.metadata.frame_id)
                saved = json.loads(line)
                assert saved["frame_id"] == packet.metadata.frame_id
                detections = [Detection.model_validate(item) for item in saved["detections"]]
                assert all(
                    detection.timestamp_seconds == packet.metadata.timestamp_seconds
                    for detection in detections
                )
                raw_fallen |= any(d.class_name == "fallen" for d in detections)
                raw_fall_or_lying |= any(d.class_name in {"fallen", "lying"} for d in detections)
                for name, pipeline in paths.items():
                    tracked = trackers[name].update(detections, packet.metadata)
                    if name == "high_recall":
                        tracked_fall_or_lying |= any(
                            d.class_name in {"fallen", "lying"} for d in tracked
                        )
                    pipeline.process_tracked(dummy, packet.metadata, tracked)
                frames += 1
            assert not source.readline(), video_id
        assert frames == record["frames"]
        counts = {name: len(p.event_manager.all_events()) for name, p in paths.items()}
        original = json.loads(
            (args.batch / "events" / f"{video_id}.json").read_text(encoding="utf-8")
        )
        assert counts["high_recall"] == original["predicted_event_count"], video_id
        row = {
            "video_id": video_id,
            "subject_id": record["subject_id"],
            "draft_fall": record["label"] == "fall",
            "draft_review_status": record["ai_draft_review_status"],
            "frames": frames,
            "raw_fallen": raw_fallen,
            "raw_fall_or_lying": raw_fall_or_lying,
            "tracked_fall_or_lying": tracked_fall_or_lying,
            "high_recall_event": counts["high_recall"] > 0,
            "high_recall_event_count": counts["high_recall"],
            "baseline_event": counts["no_immediate_posture_confirmation"] > 0,
            "baseline_event_count": counts["no_immediate_posture_confirmation"],
        }
        report["rows"].append(row)
        write_json(report_path, report)
        print(
            f"{index}/123 {video_id}: baseline={row['baseline_event_count']} "
            f"high_recall={row['high_recall_event_count']}",
            flush=True,
        )
    report["status"] = "passed"
    report["total_frames"] = sum(row["frames"] for row in report["rows"])
    report["stage_video_signal_vs_draft"] = {
        field: score(report["rows"], field)
        for field in (
            "raw_fallen",
            "raw_fall_or_lying",
            "tracked_fall_or_lying",
            "baseline_event",
            "high_recall_event",
        )
    }
    report["baseline_candidate_count"] = sum(row["baseline_event_count"] for row in report["rows"])
    report["high_recall_candidate_count"] = sum(
        row["high_recall_event_count"] for row in report["rows"]
    )
    report["draft_review_status_counts"] = dict(
        Counter(row["draft_review_status"] for row in report["rows"])
    )
    report["current_process_wall_seconds"] = time.perf_counter() - started
    write_json(report_path, report)
    print(json.dumps(report["stage_video_signal_vs_draft"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
