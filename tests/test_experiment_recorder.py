from __future__ import annotations

import json
import sys

import pytest

from fallguard.experiment import ExperimentRecorder, _command_output

pytestmark = pytest.mark.integration


def test_experiment_recorder_captures_reproducibility_and_mock_exclusion(
    development_config,
    tmp_path,
) -> None:
    run_dir = ExperimentRecorder(tmp_path).create(
        name="mock-fixture",
        config=development_config,
        mock_components=["MockProvider"],
        notes="synthetic fixture only",
    )
    environment = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    assert environment["formal_result_eligible"] is False
    assert environment["mock_components"] == ["MockProvider"]
    assert (run_dir / "config.json").is_file()
    assert (run_dir / "git.json").is_file()
    assert (run_dir / "environment-freeze.txt").is_file()


def test_experiment_commands_capture_utf8_without_locale_reader_errors() -> None:
    result = _command_output([sys.executable, "-c", "print('环境快照')"])
    assert result["returncode"] == 0
    assert result["stdout"].strip() == "环境快照"
