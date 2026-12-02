"""Local, deterministic explanations of FallGuard demo result JSON."""

# ruff: noqa: E501, RUF001

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

MAX_RESULT_BYTES = 5 * 1024 * 1024
MAX_VISIBLE_EVENTS = 50

INTERPRETER_CSS = """
.result-reading { margin: .7rem 0 1.1rem; color: var(--body-text-color); }
.result-reading .reading-lead { border: 1px solid var(--border-color-primary);
  border-radius: 12px; padding: 1rem 1.15rem; background: var(--block-background-fill); }
.result-reading .reading-lead h3 { margin: 0 0 .65rem; font-size: 1.08rem; }
.result-reading .reading-lead p { margin: .4rem 0; line-height: 1.55; }
.result-reading .reading-counts { display: flex; gap: .55rem; flex-wrap: wrap; margin: .7rem 0; }
.result-reading .reading-counts span { padding: .35rem .65rem; border-radius: 9px;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.result-reading .reading-warning { color: #8d4600; }
@media (prefers-color-scheme: dark) {
  .result-reading .reading-warning { color: #ffbc6b; }
}
.result-reading .reading-event { margin-top: .55rem; padding: .65rem .85rem;
  border: 1px solid var(--border-color-primary); border-radius: 10px;
  background: var(--block-background-fill); }
.result-reading .reading-event summary { cursor: pointer; font-weight: 650; }
.result-reading .reading-event p { margin: .55rem 0 0; line-height: 1.5; }
.result-reading .model-words { margin-top: .5rem; }
.result-reading .model-words summary { cursor: pointer; font-weight: 400; }
.result-reading .model-words p { white-space: pre-wrap; overflow-wrap: anywhere; }
"""


def read_result_json(path: str | None) -> dict[str, Any]:
    """Read a Gradio-uploaded report, rejecting large or incompatible inputs."""
    if not path:
        return {"error": "Choose a result.json file first.", "error_code": "no_file"}
    source = Path(path)
    if source.suffix.lower() != ".json" or not source.is_file():
        return {"error": "Choose an existing .json file.", "error_code": "missing_file"}
    if source.stat().st_size > MAX_RESULT_BYTES:
        return {"error": "JSON file exceeds the 5 MiB limit.", "error_code": "too_large"}
    try:
        data = json.loads(source.read_text(encoding="utf-8-sig"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        return {"error": f"Invalid JSON: {exc}", "error_code": "invalid_json"}
    if (
        not isinstance(data, dict)
        or data.get("mode") not in {"REAL", "MOCK"}
        or "error" in data
        or not isinstance(data.get("events"), list)
        or not isinstance(data.get("alerts"), list)
        or any(not isinstance(item, dict) for item in data["events"])
        or any(not isinstance(item, dict) for item in data["alerts"])
    ):
        return {
            "error": "This is not a FallGuard result JSON (mode/events/alerts).",
            "error_code": "unsupported_schema",
        }
    return data


def _text(value: Any, limit: int = 400) -> str:
    return html.escape(str(value)[:limit], quote=True)


def _frame(value: Any) -> str:
    return str(value) if type(value) is int and value >= 0 else "—"


def _confidence(value: Any) -> str | None:
    if type(value) in (int, float) and 0 <= value <= 1:
        return f"{value:.0%}"
    return None


def interpret_result(output: dict[str, Any] | None, language: str = "zh") -> str:
    """Explain decisions and evidence, without treating candidates as ground truth."""
    if not output:
        return ""
    zh = language != "en"
    if "error" in output:
        title = "无法解读此文件" if zh else "Cannot read this file"
        localized = {
            "no_file": "请先选择 result.json 文件。",
            "missing_file": "请选择存在的 .json 文件。",
            "too_large": "JSON 文件超过 5 MiB 限制。",
            "invalid_json": "文件不是有效的 JSON。",
            "unsupported_schema": "这不是本项目的结果 JSON，缺少有效的 mode、events 或 alerts。",
        }
        code = output.get("error_code")
        message = (
            localized.get(code, str(output["error"]))
            if zh and isinstance(code, str)
            else output["error"]
        )
        return (
            '<section class="result-reading"><div class="reading-lead">'
            f"<h3>{title}</h3><p>{_text(message)}</p></div></section>"
        )

    events = output.get("events", [])
    alerts = output.get("alerts", [])
    if not isinstance(events, list) or not isinstance(alerts, list):
        return interpret_result({"error": "Invalid event or alert list."}, language)
    events = [event for event in events if isinstance(event, dict)]
    alerts = [alert for alert in alerts if isinstance(alert, dict)]
    alert_count = sum(alert.get("should_alert") is True for alert in alerts)
    mode = output.get("mode")
    verdict = (
        ("模拟结果，不能用于精度评估" if zh else "Mock result; not an accuracy measure")
        if mode == "MOCK"
        else ("产生了跌倒告警决策" if zh else "A fall alert decision was made")
        if alert_count
        else ("未产生跌倒告警决策" if zh else "No fall alert decision was made")
    )
    frame_count = _frame(output.get("frames"))
    source = output.get("input_video")
    filename = Path(str(source.get("path", ""))).name if isinstance(source, dict) else ""
    filename_line = (
        f"<p>视频文件：{_text(filename, 120)}</p>"
        if zh and filename
        else f"<p>Video: {_text(filename, 120)}</p>"
        if filename
        else ""
    )
    counts = (
        f"<span>处理帧数：{frame_count}</span><span>候选事件：{len(events)}</span>"
        f"<span>告警决策：{alert_count}</span>"
        if zh
        else f"<span>Frames: {frame_count}</span><span>Candidates: {len(events)}</span>"
        f"<span>Alert decisions: {alert_count}</span>"
    )
    caution = (
        "候选事件是系统截取的复核窗口，不等于不同的真实跌倒；模型置信度不是实测精度。"
        "下列窗口结束帧也不是经人工确认的跌倒动作终点。"
        if zh
        else "Candidate events are review windows, not distinct confirmed falls; model confidence is not measured accuracy. "
        "A window's end frame is not a human-confirmed end of the fall motion."
    )
    parts = [
        '<section class="result-reading"><div class="reading-lead">',
        f"<h3>{verdict}</h3>",
        filename_line,
        f'<div class="reading-counts">{counts}</div>',
        f'<p class="reading-warning">{caution}</p>',
        "</div>",
    ]

    alerts_by_event = {str(item.get("event_id")): item for item in alerts}
    for index, event in enumerate(events[:MAX_VISIBLE_EVENTS], start=1):
        alert = alerts_by_event.get(str(event.get("event_id")))
        assessment = alert.get("semantic_assessment") if alert else None
        assessment = assessment if isinstance(assessment, dict) else {}
        decision = assessment.get("decision")
        decision_names = (
            {"fall": "跌倒", "not_fall": "未跌倒", "uncertain": "不确定"}
            if zh
            else {"fall": "Fall", "not_fall": "Not a fall", "uncertain": "Uncertain"}
        )
        decision_name = decision_names.get(
            str(decision), "无语义结论" if zh else "No semantic conclusion"
        )
        alert_name = (
            ("告警" if zh else "Alert")
            if alert and alert.get("should_alert") is True
            else ("未告警" if zh else "No alert")
            if alert
            else ("无告警记录" if zh else "No alert record")
        )
        start, end = _frame(event.get("start_frame")), _frame(event.get("end_frame"))
        track = _frame(event.get("track_id"))
        title = (
            f"候选 {index} · 轨迹 {track} · 第 {start}–{end} 帧 · {decision_name} · {alert_name}"
            if zh
            else f"Candidate {index} · track {track} · frames {start}–{end} · {decision_name} · {alert_name}"
        )
        parts.append(f'<details class="reading-event"><summary>{title}</summary>')
        metadata = event.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        if metadata.get("candidate_kind") == "motion_recheck":
            parts.append(
                "<p>这是原候选后的动作二次复核；不能仅凭候选数量计算跌倒次数。</p>"
                if zh
                else "<p>This is a motion recheck after an earlier candidate; candidate count is not fall count.</p>"
            )
        if event.get("status") == "truncated":
            parts.append(
                "<p>候选窗口在视频结束时被截断，结束帧只表示最后观察位置。</p>"
                if zh
                else "<p>The candidate window was cut off by the video end; its end frame is only the last observation.</p>"
            )
        estimate = metadata.get("fall_end_frame_exclusive_estimate")
        if type(estimate) is int and estimate >= 0:
            parts.append(
                f"<p>实验性动作终点估计：第 {estimate} 帧，尚未经人工确认。</p>"
                if zh
                else f"<p>Experimental motion end estimate: frame {estimate}; not human confirmed.</p>"
            )
        confidence = _confidence(assessment.get("confidence"))
        if confidence:
            parts.append(
                f"<p>语义模型自评置信度：{confidence}（不是实测准确率）。</p>"
                if zh
                else f"<p>Semantic model self-reported confidence: {confidence} (not measured accuracy).</p>"
            )
        if alert and alert.get("suppressed_duplicate_of_event_id"):
            parts.append(
                "<p>这条告警因与先前事件重复而被抑制。</p>"
                if zh
                else "<p>This alert was suppressed as a duplicate of an earlier event.</p>"
            )
        reason = assessment.get("reason")
        if isinstance(reason, str) and reason.strip():
            parts.append(
                '<details class="model-words"><summary>'
                + ("查看语义模型原始说明" if zh else "Show original model explanation")
                + "</summary><p>"
                + _text(reason, 1500)
                + "</p></details>"
            )
        parts.append("</details>")
    if len(events) > MAX_VISIBLE_EVENTS:
        parts.append(
            f"<p>仅展示前 {MAX_VISIBLE_EVENTS} 条候选；完整数据见原始 JSON。</p>"
            if zh
            else f"<p>Showing the first {MAX_VISIBLE_EVENTS} candidates; see the raw JSON for all records.</p>"
        )
    parts.append("</section>")
    return "".join(parts)
