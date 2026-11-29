#!/usr/bin/env python3
"""Create an approved release from a hash-bound candidate and explicit user approval."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--approval", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    candidate = read_json(args.candidate)
    preflight = read_json(args.preflight)
    approval = read_json(args.approval)
    candidate_hash = sha256(args.candidate)
    if (
        candidate.get("status") != "awaiting_human_release_approval"
        or candidate.get("signed_by") is not None
        or candidate.get("signed_at") is not None
        or preflight.get("status") != "ready_for_human_release_approval"
        or preflight.get("candidate_sha256") != candidate_hash
        or approval.get("status") != "human_approved"
        or approval.get("approval_text") != "批准签署并生成正式开发集评分"
        or approval.get("candidate_sha256") != candidate_hash
        or not approval.get("signed_by")
        or not approval.get("recorded_at")
    ):
        raise ValueError("Candidate, preflight, or explicit approval does not match")
    for name, expected in candidate["sha256"].items():
        if sha256(args.candidate.parent / name) != expected:
            raise ValueError(f"Released label file changed: {name}")
    release = dict(candidate)
    release.update(
        {
            "status": "approved",
            "signed_by": approval["signed_by"],
            "signed_at": approval["recorded_at"],
            "candidate_sha256": candidate_hash,
            "approval_record_sha256": sha256(args.approval),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(release, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": release["status"], "signed_by": release["signed_by"]}))


if __name__ == "__main__":
    main()
