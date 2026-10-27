from __future__ import annotations

import pytest

from fallguard.exceptions import ConfigurationError
from fallguard.implementation_fingerprint import execution_fingerprint, require_matching_execution


@pytest.mark.unit
def test_cached_run_rejects_changed_runtime_or_entry_point(tmp_path) -> None:
    source = tmp_path / "src/fallguard/logic.py"
    source.parent.mkdir(parents=True)
    source.write_text("version = 1\n", encoding="utf-8")
    script = tmp_path / "scripts/run.py"
    script.parent.mkdir()
    script.write_text("pass\n", encoding="utf-8")
    (script.parent / "validate_grouped_pipeline.py").write_text("pass\n", encoding="utf-8")
    fingerprint = execution_fingerprint(tmp_path, script)
    report = {"execution_fingerprint": fingerprint}
    require_matching_execution(report, fingerprint)
    source.write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="fresh output directory"):
        require_matching_execution(report, execution_fingerprint(tmp_path, script))
    source.write_text("version = 1\n", encoding="utf-8")
    script.write_text("print('changed entry point')\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="fresh output directory"):
        require_matching_execution(report, execution_fingerprint(tmp_path, script))


@pytest.mark.unit
def test_old_reports_without_implementation_provenance_cannot_be_resumed() -> None:
    with pytest.raises(ConfigurationError, match="missing or different"):
        require_matching_execution({"status": "passed"}, "current")
