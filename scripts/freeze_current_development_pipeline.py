"""Freeze a scored development implementation before any new test media is opened."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, cast
from zoneinfo import ZoneInfo

from fallguard.implementation_fingerprint import execution_fingerprint, runtime_core_sha256

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/s4-readiness-20261129"


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    candidate = read(BASE / "freeze-candidate.json")
    report_path = BASE / "current-code-online-all/online-report.json"
    score_path = BASE / "finalized-current-code/amended-label-development-score.json"
    report = read(report_path)
    score = read(score_path)
    status = read(BASE / "finalized-current-code/finalization-status.json")
    comparison = read(BASE / "finalized-current-code/review-comparison/comparison-summary.json")
    if report["status"] != "passed" or len(report["videos"]) != 123:
        raise ValueError("Full current-code development run did not pass 123/123")
    if status["status"] != "scored_current_code_development" or status["scored_videos"] != 76:
        raise ValueError("Current-code development score is not finalized")
    if comparison["status"] != "ready_for_signed_development_rescore" or comparison["issues"]:
        raise ValueError("Human review evidence cannot be carried forward safely")
    if (
        score["true_positive_events"],
        score["false_positive_events"],
        score["false_negative_events"],
    ) != (
        14,
        5,
        1,
    ):
        raise ValueError("Development score changed; selection must be revisited")
    fingerprint = execution_fingerprint(ROOT, ROOT / "scripts/validate_integrated_motion_online.py")
    core = runtime_core_sha256(ROOT)
    if (
        report["execution_fingerprint"] != candidate["execution_fingerprint"]
        or fingerprint != report["execution_fingerprint"]
    ):
        raise ValueError("Current implementation does not match the completed full run")
    if core != candidate["runtime_core_sha256"]:
        raise ValueError("Current runtime core changed since the freeze candidate")

    inputs = {
        "manifest": ROOT / "data/processed/gmdcsa24/manifest.json",
        "base_config": ROOT / "configs/validation/gmdcsa24_semantic_high_recall_small.yaml",
        "small_checkpoint": ROOT / "checkpoints/small/checkpoint_best_total.pth",
        "qwen_download_manifest": ROOT / "weights/vlm/Qwen3.5-4B/download-manifest.json",
        "amended_label_release": ROOT
        / "artifacts/event-acceptance-20261129"
        / "label-amendment-s3-fall13-end81/release-approved.json",
        "effective_config_candidate": BASE / "effective-config-candidate.json",
        "venv_freeze": BASE / "venv-1080ti-freeze.txt",
        "gpu_info": BASE / "gpu-info.txt",
    }
    for name, path in inputs.items():
        actual = sha256(path)
        if actual != candidate["source_sha256"][name]:
            raise ValueError(f"Frozen input changed: {name}")
    source_hashes = {
        "online_report": sha256(report_path),
        "development_score": sha256(score_path),
        "review_comparison": sha256(
            BASE / "finalized-current-code/review-comparison/comparison-summary.json"
        ),
        "scoring_script": sha256(ROOT / "scripts/evaluate_reviewed_events.py"),
        "external_test_protocol_draft": sha256(ROOT / "docs/external_test_protocol_20261129.md"),
        "caucafall_v4_public_avi_metadata": sha256(BASE / "caucafall-v4-public-avi-metadata.json"),
        "training_source_audit": sha256(BASE / "training-source-audit.json"),
        **candidate["source_sha256"],
    }
    gpu_samples = read(BASE / "current-code-online-all/gpu-samples.json")
    frozen = {
        "kind": "DEVELOPMENT_PIPELINE_FREEZE_FOR_PROSPECTIVE_EXTERNAL_TEST",
        "status": "pipeline_frozen_external_dataset_independence_pending",
        "frozen_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        "git_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "execution_fingerprint": fingerprint,
        "runtime_core_sha256": core,
        "development_run": {
            "videos_passed": 123,
            "frames_processed": sum(video["frames"] for video in report["videos"]),
            "wall_seconds": sum(video["wall_seconds"] for video in report["videos"]),
            "device_peak_used_mib": max(
                sample["device_used_mib"] for sample in gpu_samples["samples"]
            ),
        },
        "development_event_score": {
            "scope": "76 S1-S3 videos; 47 excluded by signed rule",
            "gt_events": 15,
            "tp": 14,
            "fp": 5,
            "fn": 1,
            "precision": score["precision"],
            "recall": score["recall"],
            "f1": score["f1"],
            "label_version": score["label_version"],
        },
        "prospective_test_controls": {
            "configuration_and_weights_change_allowed": False,
            "prompt_threshold_and_rule_change_allowed": False,
            "source_choice": (
                "CAUCAFall v4 conditional on no prior tuning exposure and overlap audit"
            ),
            "new_media_downloaded": False,
            "new_media_opened": False,
            "new_model_predictions_run": False,
            "s4_independent_test_allowed": False,
        },
        "protocol_deviation": (
            "Historical recovery-cv-v2 three-fold profile selection is incomplete for the full "
            "Small+ByteTrack+Qwen pipeline; disclose this instead of treating the old four-video "
            "Nano threshold gate as current confirmation."
        ),
        "source_sha256": source_hashes,
        "candidate_path": str(BASE / "freeze-candidate.json"),
    }
    output = BASE / "freeze-current-development-pipeline.json"
    if output.exists():
        raise FileExistsError(output)
    output.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
