#!/usr/bin/env python3
"""Reconcile frozen experiment outputs into a traceable local delivery bundle."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final-delivery-20261130"
SOURCES = {
    "E01": ROOT
    / "artifacts/event-acceptance-20261129/label-amendment-s3-fall13-end81/release-approved.json",
    "E02": ROOT
    / "artifacts/s4-readiness-20261129/finalized-current-code/amended-label-development-score.json",
    "E03": ROOT / "artifacts/development-ablation-20261130/video-score.json",
    "E04": ROOT / "artifacts/qwen-gate-ablation-20261130/score.json",
    "E05": ROOT / "artifacts/nano-small-signed-20261130/score.json",
    "E06": ROOT / "artifacts/external-test-caucafall-v4-20261130/finalized/video-score.json",
    "E07": ROOT / "artifacts/external-test-caucafall-v4-20261130/first-run/online-report.json",
    "E08": ROOT / "artifacts/external-test-caucafall-v4-20261130/human-review-import-summary.json",
    "E09": ROOT / "artifacts/external-test-caucafall-v4-20261130/human-review-clarification.json",
    "E10": OUT / "ui-http-fall/report.json",
    "E11": OUT / "ui-http-nonfall/report.json",
    "E12": ROOT / "artifacts/development-ablation-20261130/full-76/online-report.json",
    "E13": ROOT / "artifacts/nano-small-signed-20261130/full-76/online-report.json",
    "E14": ROOT / "artifacts/s4-readiness-20261129/current-code-online-all/online-report.json",
    "E15": ROOT / "artifacts/s4-readiness-20261129/freeze-current-development-pipeline.json",
    "E16": ROOT / "configs/runtime/1080ti-current-frozen.yaml",
    "E17": ROOT / "artifacts/nano-small-signed-20261130/subject-isolation-audit.md",
    "E18": ROOT / "artifacts/external-test-caucafall-v4-20261130/false-positive-review.json",
    "E19": ROOT / "artifacts/s4-readiness-20261129/s4-independence-audit.json",
    "E20": ROOT / "artifacts/s4-readiness-20261129/caucafall-v4-overlap-audit.json",
    "E21": OUT / "ui-http-empty.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def add_video_row(
    rows: list[dict[str, Any]],
    *,
    study: str,
    scope: str,
    arm: str,
    metric: dict[str, Any],
    evidence: str,
) -> None:
    rows.append(
        {
            "study": study,
            "scope": scope,
            "unit": "video",
            "arm": arm,
            "videos": metric.get("videos", metric.get("total_videos", 76)),
            "tp": metric.get("tp", metric.get("true_positive")),
            "fp": metric.get("fp", metric.get("false_positive")),
            "fn": metric.get("fn", metric.get("false_negative")),
            "tn": metric.get("tn", metric.get("true_negative")),
            "precision": metric.get("precision", metric.get("precision_on_successful")),
            "recall": metric.get("recall", metric.get("recall_on_successful")),
            "f1": metric.get("f1", metric.get("f1_on_successful")),
            "specificity": metric.get("specificity", metric.get("specificity_on_successful")),
            "coverage": metric["coverage"],
            "evidence_id": evidence,
        }
    )


def main() -> int:
    data = {key: read(path) for key, path in SOURCES.items() if path.suffix == ".json"}
    release = data["E01"]
    event = data["E02"]
    four = data["E03"]
    gate = data["E04"]
    variants = data["E05"]
    external = data["E06"]
    ext_run = data["E07"]
    human = data["E08"]
    clarification = data["E09"]
    ui_fall = data["E10"]
    ui_nonfall = data["E11"]
    ui_empty = data["E21"]
    front_run = data["E12"]
    nano_run = data["E13"]
    small_run = data["E14"]
    freeze = data["E15"]
    if (
        release["status"] != "approved"
        or len(release["included_video_ids"]) != 76
        or event["scored_video_count"] != 76
        or event["release_sha256"] != sha256(SOURCES["E01"])
        or four["status"] != "passed"
        or gate["status"] != "passed"
        or variants["status"] != "passed"
        or front_run["status"] != "passed"
        or nano_run["status"] != "passed"
        or small_run["status"] != "passed"
        or small_run["execution_fingerprint"] != freeze["execution_fingerprint"]
    ):
        raise ValueError("Signed development evidence did not reconcile")
    if (
        external["total_videos"] != 100
        or external["successful_decisions"] != 100
        or external["unavailable_decisions"] != 0
        or ext_run["status"] != "passed"
        or len(ext_run["videos"]) != 100
        or human["notes_total"] != 15
        or clarification["effective_review_counts"]["confirmed_false_positive"] != 15
    ):
        raise ValueError("External first-test or human review evidence did not reconcile")
    if (
        not all(
            item["status"] == "passed"
            and item["source_unchanged"]
            and item["report_download_http"] == 200
            and item["gallery_images"] > 0
            for item in (ui_fall, ui_nonfall)
        )
        or ui_fall["alert"] is not True
        or ui_nonfall["alert"] is not False
    ):
        raise ValueError("Current demo HTTP acceptance did not pass")
    if ui_empty["status"] != "passed" or "Upload a video" not in ui_empty["result"]["error"]:
        raise ValueError("Current demo empty-input acceptance did not pass")
    if four["groups"]["full"] != gate["groups"]["full_actual_reference"]:
        raise ValueError("Full cascade differs across development analyses")
    for key in ("tp", "fp", "fn", "tn", "precision", "recall", "f1", "specificity"):
        if four["groups"]["full"][key] != variants["groups"]["small"][key]:
            raise ValueError(f"Small development score differs: {key}")
    if (
        event["true_positive_events"] != 14
        or event["false_positive_events"] != 5
        or event["false_negative_events"] != 1
    ):
        raise ValueError("Current signed event score changed")

    video_rows: list[dict[str, Any]] = []
    for name, metric in four["groups"].items():
        add_video_row(
            video_rows,
            study="four_stage_development",
            scope="GMDCSA S1-S3 signed 76 (15 fall, 61 nonfall)",
            arm=name,
            metric=metric,
            evidence="E03",
        )
    for name in ("qwen_off", "qwen_on"):
        add_video_row(
            video_rows,
            study="qwen_gate_complete_three_view_development",
            scope="GMDCSA S1-S3 signed 76; same 90 eligible candidates",
            arm=name,
            metric=gate["groups"][name],
            evidence="E04",
        )
    for name in ("small", "nano"):
        add_video_row(
            video_rows,
            study="detector_variant_development",
            scope="GMDCSA S1-S3 signed 76 (15 fall, 61 nonfall)",
            arm=name,
            metric=variants["groups"][name],
            evidence="E05",
        )
    add_video_row(
        video_rows,
        study="preregistered_external_first_test",
        scope="CAUCAFall v4 100 (50 fall, 50 ADL)",
        arm="frozen_small_full",
        metric=external,
        evidence="E06,E07",
    )
    write_csv(
        OUT / "tables/video_results.csv",
        video_rows,
        [
            "study",
            "scope",
            "unit",
            "arm",
            "videos",
            "tp",
            "fp",
            "fn",
            "tn",
            "precision",
            "recall",
            "f1",
            "specificity",
            "coverage",
            "evidence_id",
        ],
    )
    event_row = {
        "study": "signed_S1-S3_event_development",
        "scope": "76 videos; 15 GT events; one-to-one same-person tIoU >= 0.30",
        "unit": "event",
        "tp": event["true_positive_events"],
        "fp": event["false_positive_events"],
        "fn": event["false_negative_events"],
        "precision": event["precision"],
        "recall": event["recall"],
        "f1": event["f1"],
        "evidence_id": "E01,E02",
    }
    write_csv(OUT / "tables/event_results.csv", [event_row], list(event_row))

    dev_frames = sum(row["frames"] for row in front_run["videos"])
    small_76 = [
        row for row in small_run["videos"] if row["video_id"] in release["included_video_ids"]
    ]
    if len(small_76) != 76 or sum(row["frames"] for row in small_76) != dev_frames:
        raise ValueError("Development performance frame scope changed")
    perf_rows = [
        {
            "run": "detector_tracker_temporal_shared",
            "scope": "signed 76",
            "frames": dev_frames,
            "wall_seconds": front_run["wall_seconds"],
            "fps": dev_frames / front_run["wall_seconds"],
            "peak_device_used_mib": front_run["device_sampled_peak_used_mib"],
            "timing_rule": "one shared full-video pass, includes model load; no Qwen",
            "evidence_id": "E12",
        },
        {
            "run": "small_full_cascade",
            "scope": "signed 76 extracted from original 123 run",
            "frames": dev_frames,
            "wall_seconds": variants["timing"]["small_scoped_sum_video_wall_seconds"],
            "fps": dev_frames / variants["timing"]["small_scoped_sum_video_wall_seconds"],
            "peak_device_used_mib": small_run["device_sampled_peak_used_mib"],
            "timing_rule": "sum of per-video wall time; peak is from original 123-video run",
            "evidence_id": "E05,E14",
        },
        {
            "run": "nano_full_cascade",
            "scope": "signed 76",
            "frames": dev_frames,
            "wall_seconds": variants["timing"]["nano_scoped_sum_video_wall_seconds"],
            "fps": dev_frames / variants["timing"]["nano_scoped_sum_video_wall_seconds"],
            "peak_device_used_mib": nano_run["device_sampled_peak_used_mib"],
            "timing_rule": "sum of per-video wall time; differs from Small batch",
            "evidence_id": "E05,E13",
        },
        {
            "run": "external_small_full_cascade",
            "scope": "CAUCAFall v4 100",
            "frames": sum(row["frames"] for row in ext_run["videos"]),
            "wall_seconds": ext_run["wall_seconds"],
            "fps": sum(row["frames"] for row in ext_run["videos"]) / ext_run["wall_seconds"],
            "peak_device_used_mib": ext_run["device_sampled_peak_used_mib"],
            "timing_rule": "end-to-end offline video processing; includes Qwen",
            "evidence_id": "E07",
        },
    ]
    write_csv(OUT / "tables/performance.csv", perf_rows, list(perf_rows[0]))

    failures = []
    for model in ("small", "nano"):
        for row in variants["per_video"]:
            if not row["truth_fall"] and row[model]["alert"]:
                failures.append(
                    {
                        "dataset": "GMDCSA S1-S3 signed 76",
                        "model": model,
                        "video_id": row["video_id"],
                        "activity": "ADL",
                        "truth_basis": "signed reviewed video decision",
                        "human_error_review": "no separate post-run case audit",
                        "evidence_id": "E01,E05",
                    }
                )
    external_fp = [
        row for row in external["rows"] if row["truth"] == "adl" and row["predicted_fall"]
    ]
    review_aid = data["E18"]
    file_names = {row["file_id"]: row["filename"] for row in review_aid["videos"]}
    notes = read(
        ROOT / "artifacts/external-test-caucafall-v4-20261130/human-review-notes.original.json"
    )
    note_ids = {row["file_id"] for row in notes["notes"]}
    if (
        len(external_fp) != 15
        or {row["file_id"] for row in external_fp} != note_ids
        or set(file_names) != note_ids
    ):
        raise ValueError("External false positives do not match human review notes")
    for row in external_fp:
        failures.append(
            {
                "dataset": "CAUCAFall v4 external first test",
                "model": "frozen_small_full",
                "video_id": f"{row['subject']}/{row['activity']}/{file_names[row['file_id']]}",
                "activity": row["activity"],
                "truth_basis": "publisher ADL category",
                "human_error_review": "confirmed false positive; includes Subject.9 clarification",
                "evidence_id": "E06,E08,E09,E18",
            }
        )
    write_csv(OUT / "tables/failure_cases.csv", failures, list(failures[0]))

    draft = OUT / "paper_methods_results_draft.md"
    claims = []
    for line_number, line in enumerate(draft.read_text(encoding="utf-8").splitlines(), start=1):
        ids = re.findall(r"\[claim:(C\d{3})\]", line)
        if not ids:
            continue
        evidence_match = re.search(r"\[evidence:([E\d,]+)\]", line)
        if len(ids) != 1 or evidence_match is None:
            raise ValueError(f"Claim marker is incomplete: line {line_number}")
        evidence_ids = evidence_match.group(1).split(",")
        if any(item not in SOURCES for item in evidence_ids):
            raise ValueError(f"Unknown evidence ID in claim {ids[0]}")
        normalized = re.sub(r"\[(?:claim|evidence):[^]]+\]", "", line)
        normalized = " ".join(normalized.split())
        claims.append(
            {
                "claim_id": ids[0],
                "line": line_number,
                "claim_sha256": hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                "evidence_ids": ",".join(evidence_ids),
                "machine_traceable": "yes",
                "human_verified": "pending",
            }
        )
    if len(claims) != 19 or len({row["claim_id"] for row in claims}) != 19:
        raise ValueError("Expected 19 unique draft claims")
    write_csv(OUT / "claims.csv", claims, list(claims[0]))

    manifest = {
        "kind": "LOCAL_EVIDENCE_MANIFEST_FOR_DRAFT_DELIVERY",
        "source_count": len(SOURCES),
        "machine_reconciled": True,
        "human_manuscript_verification": "pending",
        "sources": [
            {
                "evidence_id": key,
                "path": str(path),
                "sha256": sha256(path),
                "machine_readable": path.suffix == ".json",
                "human_verification": "pending",
            }
            for key, path in SOURCES.items()
        ],
        "derived_tables": [
            {"path": str(path), "sha256": sha256(path)}
            for path in (
                OUT / "tables/video_results.csv",
                OUT / "tables/event_results.csv",
                OUT / "tables/performance.csv",
                OUT / "tables/failure_cases.csv",
                OUT / "claims.csv",
            )
        ],
    }
    (OUT / "evidence_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "passed",
                "video_table_rows": len(video_rows),
                "event_table_rows": 1,
                "performance_rows": len(perf_rows),
                "failure_rows": len(failures),
                "source_count": len(SOURCES),
                "draft_claims": len(claims),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
