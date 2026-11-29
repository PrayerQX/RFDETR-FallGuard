#!/usr/bin/env python3
"""Carry forward prior human identity review only for unchanged rerun evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import url2pathname

from build_current_event_review import build_rows

from fallguard.implementation_fingerprint import execution_fingerprint

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return result


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def identity(row: dict[str, Any]) -> tuple[str, int, int, int]:
    return (
        row["video_id"],
        row["track_id"],
        row["parent_start_frame"],
        row["first_positive_frame"],
    )


def evidence_signature(row: dict[str, Any]) -> list[tuple[Any, ...]]:
    def view_signature(view: dict[str, Any]) -> tuple[str, int, str]:
        path = Path(url2pathname(urlparse(view["url"]).path)).resolve()
        if not path.is_relative_to(ROOT):
            raise ValueError(f"Evidence image outside project: {path}")
        return view["role"], view["frame"], sha256(path)

    return sorted(
        (
            member["kind"],
            member["start_frame"],
            member["semantic_decision"],
            tuple(view_signature(view) for view in member["views"]),
        )
        for member in row["members"]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--baseline-online", type=Path, required=True)
    parser.add_argument("--baseline-review-data", type=Path, required=True)
    parser.add_argument("--notes", type=Path, required=True)
    parser.add_argument("--adjudication", type=Path, required=True)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--label-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise ValueError("Choose a new or empty output directory")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    online = read_json(args.online)
    baseline = read_json(args.baseline_online)
    old_data = read_json(args.baseline_review_data)
    notes = read_json(args.notes)
    adjudication = read_json(args.adjudication)
    release = read_json(args.release)
    manifest = read_json(ROOT / "data/processed/gmdcsa24/manifest.json")
    videos = read_jsonl(args.label_dir / "video_reviews.jsonl")
    truth = read_jsonl(args.label_dir / "ground_truth_events.jsonl")
    if (
        online.get("status") != "passed"
        or len(online.get("videos", [])) != 123
        or online.get("expected_videos") != 123
        or baseline.get("status") != "passed"
        or old_data.get("online_sha256") != sha256(args.baseline_online)
        or notes.get("source_review_data_sha256") != sha256(args.baseline_review_data)
        or adjudication.get("source_human_review_sha256") != sha256(args.notes)
        or adjudication.get("physical_event_relation") != "same_human_same_fall"
        or release.get("status") != "approved"
        or online.get("execution_fingerprint")
        != execution_fingerprint(ROOT, ROOT / "scripts/validate_integrated_motion_online.py")
        or any(
            online.get(key) != baseline.get(key)
            for key in (
                "manifest_sha256",
                "base_config_sha256",
                "checkpoint_sha256",
                "qwen_config_sha256",
            )
        )
    ):
        raise ValueError("Rerun, signed labels, or prior review provenance mismatch")
    config = online["effective_config"]
    if (
        config["event"]["fall_end_estimate_position"] != "stable_midpoint"
        or config["alert"]["deduplicate_cross_track_identity_switch"] is not True
        or config["alert"]["deduplicate_episode_alerts"] is not True
    ):
        raise ValueError("Rerun does not use the intended endpoint and duplicate settings")
    records = {
        item["video_id"]: item for item in manifest["records"] if item["subject_id"] in (1, 2, 3)
    }
    order = {row["video_id"]: number for number, row in enumerate(videos, 1)}
    included = set(release["included_video_ids"])
    truth_by_video: dict[str, list[dict[str, Any]]] = {}
    for row in truth:
        truth_by_video.setdefault(row["video_id"], []).append(row)
    rows = build_rows(
        online,
        records,
        order,
        included,
        {row["video_id"]: row for row in videos},
        truth_by_video,
    )
    old_rows = {identity(row): row for row in old_data["rows"] if row["scoring_scope"]}
    new_rows = {identity(row): row for row in rows if row["scoring_scope"]}
    reviewed = {note["episode_id"]: note for note in notes["records"]}
    if (
        len(old_rows) != 21
        or len(reviewed) != 21
        or len(new_rows) != sum(row["scoring_scope"] for row in rows)
    ):
        raise ValueError("Old review or new group identities are not unique and complete")
    issues: list[dict[str, Any]] = []
    predictions: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    suppressed_cross_track: list[dict[str, Any]] = []
    alerts_by_video = {
        video["video_id"]: {alert["event_id"]: alert for alert in video["alerts"]}
        for video in online["videos"]
    }
    for key in sorted(set(old_rows) | set(new_rows)):
        old, new = old_rows.get(key), new_rows.get(key)
        if old is None or new is None:
            issues.append({"code": "positive_group_changed", "identity": key})
            continue
        note = reviewed[old["episode_id"]]
        if evidence_signature(old) != evidence_signature(new):
            issues.append({"code": "semantic_or_visual_evidence_changed", "identity": key})
            continue
        if note["person"] not in ("target", "other") or note["episode"] not in ("one", "not_fall"):
            issues.append({"code": "prior_human_mapping_unresolved", "identity": key})
            continue
        if new["retained_positive_count"] == 0:
            if new["video_id"] not in ("subject-1/fall/03", "subject-1/fall/04"):
                issues.append(
                    {"code": "new_cross_track_suppression_requires_review", "identity": key}
                )
                continue
            if new["video_id"] == "subject-1/fall/03" and set(adjudication["episode_ids"]) != {
                row["episode_id"]
                for row in old_data["rows"]
                if row["video_id"] == new["video_id"] and row["scoring_scope"]
            }:
                issues.append({"code": "human_cross_track_adjudication_changed", "identity": key})
                continue
            if (
                new["video_id"] == "subject-1/fall/04"
                and len(
                    {
                        reviewed[row["episode_id"]]["physical_event_label"]
                        for row in old_data["rows"]
                        if row["video_id"] == new["video_id"] and row["scoring_scope"]
                    }
                )
                != 1
            ):
                issues.append({"code": "prior_cross_track_event_labels_differ", "identity": key})
                continue
            if new["suppressed_positive_count"] < 1:
                issues.append(
                    {"code": "positive_group_disappeared_without_suppression", "identity": key}
                )
                continue
            alerts = alerts_by_video[new["video_id"]]
            retained_ids = {event_id for event_id, alert in alerts.items() if alert["should_alert"]}
            suppressed_members = [
                member for member in new["members"] if member["suppressed_duplicate"]
            ]
            if any(
                alerts[member["event_id"]]["suppressed_duplicate_of_event_id"] not in retained_ids
                for member in suppressed_members
            ):
                issues.append({"code": "cross_track_suppression_target_invalid", "identity": key})
                continue
            suppressed_cross_track.append(
                {"video_id": new["video_id"], "track_id": new["track_id"], "identity": key}
            )
            continue
        if new["retained_positive_count"] != 1:
            issues.append({"code": "unexpected_retained_alert_count", "identity": key})
            continue
        end = new["endpoint_frame_exclusive"]
        prediction = {
            "event_id": new["episode_id"],
            "video_id": new["video_id"],
            "person_local_id": "person-1" if note["person"] == "target" else "person-other",
            "start_frame": new["first_positive_frame"],
            "end_frame_exclusive": end,
            "endpoint_status": new["endpoint_status"],
            "prior_human_review_episode_id": old["episode_id"],
            "prior_human_event_relation": note["episode"],
            "review_carryforward": "unchanged_track_start_semantic_and_keyframe_signature",
        }
        (predictions if end is not None else incomplete).append(prediction)
    if sorted(item["video_id"] for item in suppressed_cross_track) != [
        "subject-1/fall/03",
        "subject-1/fall/04",
    ]:
        issues.append({"code": "expected_cross_track_suppression_not_observed"})
    if len({video["video_id"] for video in online["videos"]}) != 123 or set(records) != {
        video["video_id"] for video in online["videos"]
    }:
        issues.append({"code": "video_coverage_changed"})
    summary = {
        "status": (
            "ready_for_signed_development_rescore" if not issues else "needs_human_delta_review"
        ),
        "issues": issues,
        "prior_human_groups": len(old_rows),
        "new_positive_groups_official_scope": len(new_rows),
        "retained_predictions": len(predictions) + len(incomplete),
        "complete_predictions": len(predictions),
        "incomplete_predictions": len(incomplete),
        "suppressed_cross_track_groups": suppressed_cross_track,
        "source_sha256": {
            "online": sha256(args.online),
            "baseline_online": sha256(args.baseline_online),
            "baseline_review_data": sha256(args.baseline_review_data),
            "human_notes": sha256(args.notes),
            "adjudication": sha256(args.adjudication),
            "label_release": sha256(args.release),
        },
    }
    (args.output_dir / "comparison-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if issues:
        print(json.dumps({"status": summary["status"], "issues": issues}, ensure_ascii=False))
        return 2
    bundle = {
        "kind": "HASH_BOUND_REVIEW_CARRIED_FORWARD_RERUN_PREDICTIONS",
        "formal_ground_truth": False,
        "source_sha256": summary["source_sha256"],
        "processed_video_ids": release["included_video_ids"],
        "predictions": predictions,
        "incomplete_predictions": incomplete,
    }
    (args.output_dir / "prediction-bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": summary["status"], "predictions": len(predictions)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
