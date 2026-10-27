#!/usr/bin/env python3
"""Inspect local readiness; optionally run reproducible quality checks without paid APIs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from fallguard.readiness import project_readiness


def quality_checks(root: Path) -> dict[str, Any]:
    commands = [
        ["-m", "ruff", "format", "--check", "."],
        ["-m", "ruff", "check", "."],
        ["-m", "mypy", "src", "app", "scripts"],
        ["-m", "pytest", "-q", "-m", "not gpu and not api and not slow"],
        ["-m", "compileall", "-q", "src", "app", "scripts", "tests", "datasets"],
    ]
    results = []
    for arguments in commands:
        started = time.perf_counter()
        result: dict[str, Any]
        try:
            process = subprocess.run(
                [sys.executable, *arguments],
                cwd=root,
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
            )
            result = {
                "command": [sys.executable, *arguments],
                "exit_code": process.returncode,
                "output": (process.stdout + process.stderr)[-6000:],
            }
        except (OSError, subprocess.TimeoutExpired) as exc:
            result = {"command": [sys.executable, *arguments], "exit_code": -1, "output": str(exc)}
        result["seconds"] = round(time.perf_counter() - started, 3)
        results.append(result)
    return {
        "status": "PASSED" if all(item["exit_code"] == 0 for item in results) else "FAILED",
        "paid_api_tests_run": False,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument(
        "--release", type=Path, help="human-signed release to check; never modified"
    )
    parser.add_argument("--run-quality", action="store_true")
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file():
        parser.error("--root must point to the project directory containing pyproject.toml")
    report = project_readiness(root, release_path=args.release)
    if args.run_quality:
        report["quality_checks"] = quality_checks(root)
    rendered = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered, encoding="utf-8")
    # Files retain UTF-8; escaped console JSON also works under Windows GBK/ASCII consoles.
    print(json.dumps(report, indent=2, ensure_ascii=True))
    if report["quality_checks"]["status"] == "FAILED":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
