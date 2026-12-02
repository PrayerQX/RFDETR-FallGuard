from __future__ import annotations

# ruff: noqa: RUF001
import json

from app.result_interpreter import interpret_result, read_result_json


def test_interpreter_separates_candidates_alerts_and_unconfirmed_endpoints() -> None:
    result = {
        "mode": "REAL",
        "frames": 181,
        "events": [
            {
                "event_id": "first",
                "track_id": 1,
                "start_frame": 0,
                "end_frame": 180,
                "status": "truncated",
                "metadata": {"fall_end_frame_exclusive_estimate": 122},
            },
            {
                "event_id": "second",
                "track_id": 1,
                "start_frame": 99,
                "end_frame": 129,
                "metadata": {"candidate_kind": "motion_recheck"},
            },
        ],
        "alerts": [
            {
                "event_id": "first",
                "should_alert": False,
                "semantic_assessment": {
                    "decision": "not_fall",
                    "confidence": 0.95,
                    "reason": "<script>alert(1)</script>",
                },
            },
            {
                "event_id": "second",
                "should_alert": True,
                "semantic_assessment": {"decision": "fall", "confidence": 0.9},
            },
        ],
    }
    chinese = interpret_result(result, "zh")
    english = interpret_result(result, "en")
    assert "候选事件：2" in chinese and "告警决策：1" in chinese
    assert "被截断" in chinese and "第 122 帧，尚未经人工确认" in chinese
    assert "动作二次复核" in chinese
    assert "候选 1" in chinese and "未告警" in chinese
    assert "候选 2" in chinese and "告警" in chinese
    assert "<script>" not in chinese and "&lt;script&gt;" in chinese
    assert "Candidates: 2" in english and "Alert decisions: 1" in english


def test_uploaded_report_reader_validates_shape_and_size(tmp_path) -> None:
    source = tmp_path / "result.json"
    content = {"mode": "REAL", "events": [], "alerts": []}
    source.write_text(json.dumps(content), encoding="utf-8")
    assert read_result_json(str(source)) == content

    source.write_text("{broken", encoding="utf-8")
    invalid = read_result_json(str(source))
    assert "Invalid JSON" in invalid["error"]
    assert "不是有效的 JSON" in interpret_result(invalid, "zh")
    source.write_text(json.dumps({"events": [], "alerts": []}), encoding="utf-8")
    assert "not a FallGuard result" in read_result_json(str(source))["error"]
    source.write_bytes(b"x" * (5 * 1024 * 1024 + 1))
    assert "5 MiB" in read_result_json(str(source))["error"]
    assert "Choose" in read_result_json(None)["error"]
