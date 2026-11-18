"""Compare five alert policies on the same cached development detections and local Qwen."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter
from typing import Any

from evaluate_motion_rechecks import metrics
from validate_1080ti import sha256

from fallguard.alert import has_complete_views
from fallguard.config import AppConfig, load_config
from fallguard.events.replay import cached_detections
from fallguard.factory import build_pipeline
from fallguard.implementation_fingerprint import execution_fingerprint
from fallguard.schemas import AlertDecision, SemanticAssessment, SemanticReviewRequest
from fallguard.semantic.providers.local_qwen import LocalQwenProvider
from fallguard.session import make_session_id
from fallguard.tracking.bytetrack_adapter import ByteTrackAdapter
from fallguard.video import VideoReader

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("temporal", "three", "three_gate", "five", "four_five")
RequestKey = tuple[str, tuple[str, ...]]


class MeasuredQwen(LocalQwenProvider):
    """Reuse identical deterministic model requests within a single video."""

    def __init__(self, model_path: Path) -> None:
        super().__init__(model_path)
        self.results: dict[RequestKey, tuple[SemanticAssessment, float]] = {}
        self.calls: Counter[int] = Counter()
        self.logical_seconds = 0.0
        self.measured_seconds = 0.0
        self.failures = 0

    def next_arm(self) -> None:
        self.calls.clear()
        self.logical_seconds = 0.0
        self.measured_seconds = 0.0
        self.failures = 0

    def review(self, request: SemanticReviewRequest) -> SemanticAssessment:
        hashes = tuple(sha256(ref.path) for ref in request.image_refs)
        if hashes != tuple(ref.sha256 for ref in request.image_refs):
            raise ValueError("Semantic input image hash mismatch")
        key = request.text_context, hashes
        self.calls[len(hashes)] += 1
        if key not in self.results:
            started = perf_counter()
            try:
                assessment = super().review(request)
            except Exception:
                self.failures += 1
                raise
            finally:
                elapsed = perf_counter() - started
                self.measured_seconds += elapsed
                self.logical_seconds += elapsed
            self.results[key] = assessment, elapsed
            return assessment.model_copy()
        assessment, elapsed = self.results[key]
        self.logical_seconds += elapsed
        return assessment.model_copy()


def arm_config(base: AppConfig, arm: str, model_path: Path) -> AppConfig:
    config = base.model_copy(deep=True)
    config.alert.high_temporal_risk_can_alert = arm == "temporal"
    config.alert.require_complete_views_for_alert = arm in {"three_gate", "five", "four_five"}
    config.semantic.provider = "none" if arm == "temporal" else "local_qwen"
    config.semantic.model = None if arm == "temporal" else model_path.name
    config.semantic.local_model_path = None if arm == "temporal" else model_path
    config.semantic.five_view_confirmation_enabled = arm in {"five", "four_five"}
    config.semantic.incomplete_context_confirmation_enabled = arm == "four_five"
    config.semantic.max_images = 5 if config.semantic.five_view_confirmation_enabled else 3
    return config


def run_clip(
    config: AppConfig,
    record: dict[str, Any],
    video: Path,
    cache: Path,
    output: Path,
    provider: MeasuredQwen,
) -> dict[str, Any]:
    provider.next_arm()
    started = perf_counter()
    pipeline = build_pipeline(config, with_real_frontend=False, keyframe_output_dir=output)
    tracker = ByteTrackAdapter(config.tracking)
    if config.semantic.provider == "local_qwen":
        pipeline.semantic_router.providers["local_qwen"] = provider
    alerts: list[AlertDecision] = []
    frames = 0
    try:
        with (
            cache.open(encoding="utf-8") as detections,
            VideoReader(
                video, source_id=record["video_id"], session_id=make_session_id("policy-matrix")
            ) as reader,
        ):
            for packet in reader.frames():
                line = detections.readline()
                if not line.strip():
                    raise ValueError("Detector cache ended before the video")
                tracked = tracker.update(
                    cached_detections(json.loads(line), packet.metadata), packet.metadata
                )
                alerts.extend(
                    pipeline.process_tracked(packet.image_bgr, packet.metadata, tracked).alerts
                )
                frames += 1
            if frames != record["frames"] or detections.read().strip():
                raise ValueError("Video and detector cache frame counts differ")
        alerts.extend(pipeline.finish().alerts)
        events = pipeline.all_events()
        if provider.failures or any(
            e.metadata.get("five_view_status") in {"pending", "fallback_provider_error"}
            for e in events
        ):
            raise RuntimeError(f"Semantic review did not complete for {record['video_id']}")
        alerts_by_id = {a.event_id: a for a in alerts}
        if len(alerts_by_id) != len(alerts) or alerts_by_id.keys() != {e.event_id for e in events}:
            raise RuntimeError(f"Candidate/alert mismatch for {record['video_id']}")
        return {
            "predicted": any(a.should_alert for a in alerts),
            "positive_alerts": sum(a.should_alert for a in alerts),
            "logical_calls_by_image_count": dict(provider.calls),
            "qwen_seconds": provider.logical_seconds,
            "replay_seconds_excluding_model_calls": perf_counter()
            - started
            - provider.measured_seconds,
            "missing_views": sum(not has_complete_views(e) for e in events),
            "candidates": [
                {
                    "track": e.track_id,
                    "start_frame": e.start_frame,
                    "end_frame": e.end_frame,
                    "kind": e.metadata.get("candidate_kind"),
                    "primary_views": [
                        [f.role.value, f.frame_id, ref.sha256]
                        for f in e.keyframes
                        if (ref := f.person_crop or f.full_frame) is not None
                    ],
                }
                for e in events
            ],
        }
    finally:
        pipeline.semantic_router.providers.pop("local_qwen", None)
        pipeline.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    scope = parser.add_mutually_exclusive_group(required=True)
    scope.add_argument("--all-development", action="store_true")
    scope.add_argument("--video-id", action="append")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    manifest_path = ROOT / "data/processed/gmdcsa24/manifest.json"
    config_path = ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml"
    labels_path = ROOT / "artifacts/ai-assistance/20261017/development-snapshot/video_reviews.jsonl"
    weights = ROOT / "checkpoints/small/checkpoint_best_total.pth"
    model_path = ROOT / "weights/vlm/Qwen3.5-4B"
    cache_dir = ROOT / "artifacts/full-rerun-1080ti-20261018/batch"
    cache_report_path = cache_dir / "report.json"
    cache_report = json.loads(cache_report_path.read_text(encoding="utf-8"))
    for key, path in (
        ("manifest_sha256", manifest_path),
        ("config_sha256", config_path),
        ("checkpoint_sha256", weights),
    ):
        if sha256(path) != cache_report[key]:
            raise ValueError(f"Detector cache provenance mismatch: {key}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = {r["video_id"]: r for r in manifest["records"] if r["subject_id"] in (1, 2, 3)}
    ids = sorted(records if args.all_development else args.video_id)
    if len(set(ids)) != len(ids) or set(ids) - records.keys():
        raise ValueError("Choose distinct S1-S3 development videos")
    labels = {
        r["video_id"]: r
        for r in map(json.loads, labels_path.read_text(encoding="utf-8").splitlines())
    }
    for vid in ids:
        if labels[vid]["review_status"] != "reviewed" or labels[vid]["video_decision"] not in {
            "fall",
            "not_fall",
        }:
            raise ValueError(f"No reviewed binary video label for {vid}")
    dataset = (
        ROOT
        / "data/raw/gmdcsa24/extracted"
        / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
    )
    caches = {r["video_id"]: (ROOT / r["output"]).resolve() for r in cache_report["videos"]}
    base = load_config(config_path)
    base.event.motion_recheck_enabled = True
    base.event.motion_recheck_threshold = 0.1
    base.privacy.retain_full_frames = True
    base.benchmark.formal = False
    configs = {arm: arm_config(base, arm, model_path) for arm in ARMS}
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "matrix.json"
    model_hashes = {
        p.name: sha256(p)
        for p in sorted(model_path.iterdir())
        if p.suffix in {".json", ".jinja", ".txt", ".safetensors"}
    }
    report: dict[str, Any] = {
        "status": "running",
        "scope": "REVIEWED_DEVELOPMENT_CLIP_LEVEL_CACHED_DETECTOR",
        "planned_video_ids": ids,
        "cache_report_sha256": sha256(cache_report_path),
        "detector_checkpoint_sha256": cache_report["checkpoint_sha256"],
        "manifest_sha256": sha256(manifest_path),
        "labels_sha256": sha256(labels_path),
        "model_file_sha256": model_hashes,
        "execution_fingerprint": execution_fingerprint(ROOT, Path(__file__)),
        "effective_configs": {arm: c.model_dump(mode="json") for arm, c in configs.items()},
        "videos": [],
    }

    def save() -> None:
        temp = report_path.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temp.replace(report_path)

    provider = MeasuredQwen(model_path)
    try:
        save()
        started = perf_counter()
        provider.load()
        report["qwen_load_seconds"] = perf_counter() - started
        for vid in ids:
            record = records[vid]
            video = (dataset / record["relative_path"]).resolve()
            cache = caches[vid]
            if (
                not video.is_relative_to(dataset.resolve())
                or sha256(video) != record["sha256"]
                or not cache.is_relative_to(cache_dir.resolve())
            ):
                raise ValueError(f"Unexpected video or cache path: {vid}")
            row: dict[str, Any] = {
                "video_id": vid,
                "expected": labels[vid]["video_decision"] == "fall",
                "frames": record["frames"],
                "cache_sha256": sha256(cache),
                "arms": {},
            }
            provider.results.clear()
            for arm, config in configs.items():
                arm_result = run_clip(config, record, video, cache, output / "keyframes", provider)
                row["arms"][arm] = arm_result
                if arm_result["candidates"] != row["arms"]["temporal"]["candidates"]:
                    raise ValueError(f"Candidate identity or primary image changed: {vid}, {arm}")
                print(f"{vid} {arm}: {arm_result['logical_calls_by_image_count']}", flush=True)
            row["physical_model_calls"] = len(provider.results)
            report["videos"].append(row)
            save()
        rows = report["videos"]
        report["summary"] = {}
        for arm in ARMS:
            scores = [
                {"expected": r["expected"], "predicted": r["arms"][arm]["predicted"]} for r in rows
            ]
            calls: Counter[int] = Counter()
            for r in rows:
                calls.update(r["arms"][arm]["logical_calls_by_image_count"])
            report["summary"][arm] = {
                **metrics(scores, "predicted"),
                "calls_by_image_count": dict(calls),
                "qwen_seconds": sum(r["arms"][arm]["qwen_seconds"] for r in rows),
                "replay_seconds_excluding_model_calls": sum(
                    r["arms"][arm]["replay_seconds_excluding_model_calls"] for r in rows
                ),
                "missing_views": sum(r["arms"][arm]["missing_views"] for r in rows),
                "candidates": sum(len(r["arms"][arm]["candidates"]) for r in rows),
                "false_positives": [
                    r["video_id"] for r in rows if not r["expected"] and r["arms"][arm]["predicted"]
                ],
                "false_negatives": [
                    r["video_id"] for r in rows if r["expected"] and not r["arms"][arm]["predicted"]
                ],
            }
        if report["execution_fingerprint"] != execution_fingerprint(ROOT, Path(__file__)):
            raise ValueError("Execution source changed during the run")
        report["status"] = "passed"
        print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    except BaseException as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        provider.close()
        save()


if __name__ == "__main__":
    main()
