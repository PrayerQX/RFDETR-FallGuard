"""Print a read-only feasibility audit; historical outputs are not a new benchmark."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from fallguard.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    configs = {}
    for name in ("recheck", "three-views", "five-views", "context"):
        path = ROOT / f"configs/runtime/1080ti-motion-{name}-experiment.yaml"
        configs[name] = load_config(path).model_dump(mode="json")
    sections = ("detector", "tracking", "temporal", "event")
    result: dict[str, Any] = {
        "scope": "STATIC_CONFIG_AND_HISTORICAL_RECORD_AUDIT_NOT_NEW_INFERENCE",
        "frontend_sections_equal": {
            section: all(c[section] == configs["recheck"][section] for c in configs.values())
            for section in sections
        },
        "variants": {
            name: {
                "max_images": c["semantic"]["max_images"],
                "three_view_gate": c["alert"]["require_complete_views_for_alert"],
                "five_view": c["semantic"]["five_view_confirmation_enabled"],
                "incomplete_context": c["semantic"]["incomplete_context_confirmation_enabled"],
                "retain_full_frames": c["privacy"]["retain_full_frames"],
            }
            for name, c in configs.items()
        },
        "historical_reports": [],
    }
    paths = [
        "artifacts/keyframe-replay-20261028/integrated-online-all-v2/online-report.json",
        "artifacts/acceptance-20261028/context-online-all/online-report.json",
    ]
    for relative in paths:
        path = ROOT / relative
        if not path.exists():
            result["historical_reports"].append({"path": relative, "available": False})
            continue
        raw = path.read_bytes()
        report = json.loads(raw)
        videos = report["videos"]
        row: dict[str, Any] = {
            "path": relative,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "execution_fingerprint": report["execution_fingerprint"],
            "checkpoint_sha256": report["checkpoint_sha256"],
            "manifest_sha256": report["manifest_sha256"],
            "formal_ground_truth": report["formal_ground_truth"],
            "videos": len(videos),
            "frames": sum(v["frames"] for v in videos),
            "wall_seconds": report["wall_seconds"],
            "recorded_assessments": sum(len(v["semantic_assessments"]) for v in videos),
            "selected_case_records": [],
        }
        for video in videos:
            if video["video_id"] not in {
                "subject-2/fall/03",
                "subject-2/fall/16",
                "subject-3/fall/06",
            }:
                continue
            row["selected_case_records"].append(
                {
                    "video_id": video["video_id"],
                    "events": [
                        {
                            "event_id": e["event_id"],
                            "frames": [[k["role"], k["frame_id"]] for k in e["keyframes"]],
                        }
                        for e in video["events"]
                    ],
                    "alerts": [
                        {
                            "event_id": a["event_id"],
                            "should_alert": a["should_alert"],
                            "semantic_decision": (a.get("semantic_assessment") or {}).get(
                                "decision"
                            ),
                        }
                        for a in video["alerts"]
                    ],
                }
            )
        result["historical_reports"].append(row)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
