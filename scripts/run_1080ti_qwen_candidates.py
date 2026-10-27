#!/usr/bin/env python3
"""Run pinned local Qwen on S1-S3 candidate bundles, including missing-view events."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from validate_1080ti import GPUSampler, memory, sha256, write_json


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "artifacts/ai-draft-1080ti-20261018")
    parser.add_argument(
        "--candidate-manifest",
        type=Path,
        help="single Small candidate bundle; default uses the historic Small and Nano bundles",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.chdir(root)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForMultimodalLM, AutoProcessor

    from fallguard.implementation_fingerprint import (
        execution_fingerprint,
        require_matching_execution,
    )
    from fallguard.semantic.providers.local_qwen import LocalQwenProvider
    from fallguard.semantic.requests import candidate_request

    torch.set_num_threads(4)
    manifest_paths = (
        {"small": args.candidate_manifest}
        if args.candidate_manifest is not None
        else {
            "small": root
            / "artifacts/semantic/gmdcsa24-recovery-v2-eventwise/semantic-candidate-manifest.json",
            "nano": (
                root
                / "artifacts/semantic/gmdcsa24-recovery-v2-eventwise-nano"
                / "semantic-candidate-manifest.json"
            ),
        }
    )
    candidates = []
    for variant, path in manifest_paths.items():
        bundle = json.loads(path.read_text(encoding="utf-8"))
        assert bundle["formal_ground_truth"] is False
        for candidate in bundle["candidates"]:
            assert candidate["subject_id"] in (1, 2, 3)
            candidates.append((variant, candidate))
    expected_count = len(candidates) if args.candidate_manifest is not None else 30
    assert expected_count > 0
    assert len({(variant, item["candidate_id"]) for variant, item in candidates}) == len(candidates)
    assert len(candidates) == expected_count
    model_path = root / "weights/vlm/Qwen3.5-4B"
    report_path = args.output / "qwen-candidates.json"
    fingerprint = execution_fingerprint(root, Path(__file__))
    if report_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        require_matching_execution(report, fingerprint)
        assert report["model_config_sha256"] == sha256(model_path / "config.json")
        assert report["manifest_sha256"] == {v: sha256(p) for v, p in manifest_paths.items()}
        if (
            report["status"] == "passed"
            and len(report["rows"]) == expected_count
            and all(r["status"] == "passed" for r in report["rows"])
        ):
            print(f"Existing complete report: {report_path}", flush=True)
            return 0
        report["rows"] = [r for r in report["rows"] if r["status"] == "passed"]
    else:
        report = {
            "status": "running",
            "scope": f"S1-S3 {expected_count} candidates",
            "formal_ground_truth": False,
            "execution_fingerprint": fingerprint,
            "precision": "fp16",
            "attention": "eager",
            "model_config_sha256": sha256(model_path / "config.json"),
            "manifest_sha256": {v: sha256(p) for v, p in manifest_paths.items()},
            "candidates_expected": expected_count,
            "rows": [],
        }
    completed = {(r["variant"], r["candidate_id"]) for r in report["rows"]}
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    provider: LocalQwenProvider | None = None
    try:
        load_started = time.perf_counter()
        processor_factory: Any = AutoProcessor
        processor = processor_factory.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False
        )
        model = AutoModelForMultimodalLM.from_pretrained(
            model_path,
            dtype=torch.float16,
            device_map={"": 0},
            attn_implementation="eager",
            local_files_only=True,
            trust_remote_code=False,
        ).eval()
        torch.cuda.synchronize()
        report["load_seconds"] = time.perf_counter() - load_started
        assert {str(p.device) for p in model.parameters()} == {"cuda:0"}
        provider = LocalQwenProvider(model_path, model_name="Qwen3.5-4B")
        provider._model = model
        provider._processor = processor
        for index, (variant, candidate) in enumerate(candidates, start=1):
            if (variant, candidate["candidate_id"]) in completed:
                continue
            row = {
                "variant": variant,
                "candidate_id": candidate["candidate_id"],
                "video_id": candidate["video_id"],
                "keyframe_person_binding": candidate.get(
                    "keyframe_person_binding", "legacy_unverified"
                ),
            }
            tick = time.perf_counter()
            try:
                request = candidate_request(candidate)
                row["image_sha256"] = [x.sha256 for x in request.image_refs]
                row["image_roles"] = [x.role.value for x in request.event.keyframes]
                row["image_timestamps_seconds"] = [
                    x.timestamp_seconds for x in request.event.keyframes
                ]
                row["track_id"] = request.event.track_id
                row["session_id"] = request.event.session_id
                assessment = provider.review(request)
                torch.cuda.synchronize()
                row["status"] = "passed"
                row["assessment"] = assessment.model_dump(mode="json")
                row["decision"] = assessment.decision
                row["latency_seconds"] = assessment.latency_ms / 1000
            except Exception as exc:
                row["status"] = "failed"
                row["error"] = str(exc)
                row["traceback"] = traceback.format_exc()
            row["wall_seconds"] = time.perf_counter() - tick
            report["rows"].append(row)
            write_json(report_path, report)
            print(
                f"{index}/{expected_count} {variant} {candidate['candidate_id']} "
                f"{row['status']} {row.get('decision', '')}: {row['wall_seconds']:.2f}s",
                flush=True,
            )
        report["status"] = (
            "passed"
            if len(report["rows"]) == expected_count
            and all(r["status"] == "passed" for r in report["rows"])
            else "partial"
        )
        report["decision_counts"] = dict(
            Counter(r.get("decision", "error") for r in report["rows"])
        )
        successful_latencies = [
            r["latency_seconds"] for r in report["rows"] if r["status"] == "passed"
        ]
        report["median_latency_seconds"] = (
            statistics.median(successful_latencies) if successful_latencies else None
        )
        report["cuda_memory"] = memory(torch)
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        if provider is not None:
            provider.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (r["device_used_mib"] for r in sampler.rows), default=None
        )
        write_json(
            args.output / "qwen-gpu-samples.json",
            {"samples": sampler.rows, "errors": sampler.errors},
        )
        write_json(report_path, report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
