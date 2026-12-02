"""Session-scoped Gradio prototype with explicit real/mock and privacy boundaries."""

# ruff: noqa: E501, RUF001

from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Any, TypedDict

from app.result_interpreter import INTERPRETER_CSS, interpret_result, read_result_json
from fallguard.config import AppConfig, load_config
from fallguard.exceptions import ConfigurationError
from fallguard.factory import build_pipeline
from fallguard.mock_run import run_mock_vertical_slice
from fallguard.pipeline import FallGuardPipeline
from fallguard.session import make_session_id
from fallguard.status import environment_status
from fallguard.video import VideoReader


class LocaleText(TypedDict):
    """UI strings and provider labels for one language."""

    hero: str
    analyze_tab: str
    status_tab: str
    guide_tab: str
    json_tab: str
    upload_heading: str
    video: str
    mode: str
    real_mode: str
    mock_mode: str
    settings: str
    settings_mock: str
    settings_ready: str
    settings_need_weights: str
    settings_missing_weights: str
    settings_cloud_consent: str
    settings_invalid: str
    settings_no_semantic: str
    settings_local_semantic: str
    settings_mock_semantic: str
    settings_cloud_semantic: str
    model: str
    weights: str
    weights_placeholder: str
    weights_required: str
    weights_required_placeholder: str
    provider: str
    consent: str
    run: str
    run_mock: str
    result_heading: str
    summary_empty: str
    gallery: str
    download: str
    details: str
    output: str
    interpret_heading: str
    json_heading: str
    json_intro: str
    json_file: str
    json_button: str
    json_details: str
    json_raw: str
    status_heading: str
    status_intro: str
    status_details: str
    models: str
    gpu: str
    datasets: str
    training: str
    api: str
    refresh: str
    guide_heading: str
    guide: str
    provider_choices: list[tuple[str, str]]
    result_error: str
    result_alert: str
    result_clear: str
    result_mock: str
    result_counts: str
    result_caution: str


UI_TEXT: dict[str, LocaleText] = {
    "zh": {
        "hero": """<div class="hero-content">
          <div class="hero-eyebrow"><span class="signal-dot"></span> RF-DETR / FALLGUARD <span class="hero-separator"></span> VISION ANALYTICS</div>
          <h1>跌倒行为<span>智能分析</span></h1>
          <p>上传完整视频，查看事件候选、语义判定与关键帧证据。离线处理，不提供持续实时监控。</p>
          <div class="hero-steps" aria-label="分析流程">
            <span><b>01</b> 上传视频</span><i></i><span><b>02</b> 配置推理</span><i></i><span><b>03</b> 查看证据</span>
          </div>
        </div>""",
        "analyze_tab": "视频分析",
        "status_tab": "系统状态",
        "guide_tab": "使用说明",
        "json_tab": "JSON 解读",
        "upload_heading": "### 01 / 视频输入",
        "video": "上传视频或录制片段",
        "mode": "运行模式",
        "real_mode": "真实离线分析",
        "mock_mode": "模拟流程（仅演示）",
        "settings": "02 / 推理配置",
        "settings_mock": "**模拟演示已选中** · 无需上传视频。检测模型、语义方式和权重路径在此模式下不参与运行。",
        "settings_ready": "**配置检查通过** · {model} · {provider}。上传视频后可启动分析；实际模型加载仍以运行结果为准。",
        "settings_need_weights": "**需要匹配的 {model} 检查点** · 当前配置的权重属于 {configured}。请填写本地 {model} 微调权重路径，或改回 {configured}。",
        "settings_missing_weights": "**找不到权重文件** · 请检查填写的本地路径。",
        "settings_cloud_consent": "**等待云端授权** · 选用云端语义复核时，须勾选下方的关键帧发送同意项。",
        "settings_invalid": "**配置暂不可运行** · {reason}",
        "settings_no_semantic": "不做语义复核；结果不会包含语义模型的判断。",
        "settings_local_semantic": "关键帧由本机 Qwen 复核，不发送到云端。",
        "settings_mock_semantic": "语义结果由模拟器生成，不能用于精度评估。",
        "settings_cloud_semantic": "关键帧将发送给所选云端服务。",
        "model": "检测模型",
        "weights": "本地权重路径（可选）",
        "weights_placeholder": "留空时使用当前配置中的检查点",
        "weights_required": "本地 {model} 微调权重路径（必填）",
        "weights_required_placeholder": "填写与 {model} 匹配的本地检查点文件路径",
        "provider": "语义复核方式",
        "consent": "我同意将选定的人物关键帧发送给所选云端服务",
        "run": "启动分析  →",
        "run_mock": "运行模拟演示  →",
        "result_heading": "### 03 / 分析输出",
        "summary_empty": "**等待分析结果**\n\n上传视频并启动分析。候选事件只是待复核片段，不等于跌倒告警。",
        "gallery": "事件关键帧（按事件和时间排序）",
        "download": "下载本次结果 JSON",
        "details": "查看原始结构化结果",
        "output": "原始结果 JSON",
        "interpret_heading": "#### 事件证据解读",
        "json_heading": "### 04 / JSON 结果解读",
        "json_intro": "上传本项目演示页生成的 result.json。文件只在本机解析，不会调用云端模型。",
        "json_file": "选择 result.json",
        "json_button": "解析文件  →",
        "json_details": "查看上传的原始 JSON",
        "json_raw": "上传文件内容",
        "status_heading": "### 本机运行状态",
        "status_intro": "这里显示本机模型、显卡和数据准备情况；诊断信息不会自动进行训练或付费 API 调用。",
        "status_details": "查看详细诊断数据",
        "models": "模型与检查点",
        "gpu": "显卡与 CUDA",
        "datasets": "数据集",
        "training": "训练与验证准备",
        "api": "API 密钥配置",
        "refresh": "刷新状态",
        "guide_heading": "### 如何使用",
        "guide": "1. 上传本地视频或录制片段，保持“真实离线分析”。\n2. 检查模型和语义复核设置，点击“启动分析”。\n3. 直接阅读结果解读，再查看候选关键帧；可下载 JSON 留存。已有 result.json 可到“JSON 解读”单独查看。\n\n**说明：**“模拟流程”只用于界面检查，结果不能当作实验精度。新视频的模型结论仍需人工核对。正式评估以已冻结的数据、标签、模型和评分程序为准；本页单次上传不是独立测试。云端服务只有在明确选择并同意后才可接收关键帧。",
        "provider_choices": [
            ("本地 Qwen", "local_qwen"),
            ("不做语义复核", "none"),
            ("模拟语义复核", "mock"),
            ("OpenAI 云端", "openai"),
            ("DeepSeek 云端", "deepseek"),
        ],
        "result_error": "**处理失败**",
        "result_alert": "**检测到跌倒告警**",
        "result_clear": "**未产生跌倒告警**",
        "result_mock": "**模拟流程已完成** · 此结果不能用于精度评估。",
        "result_counts": "处理帧数：{frames} · 候选事件：{events} · 最终告警：{alerts}",
        "result_caution": "候选事件表示系统提取了待复核片段，并不代表已判定跌倒。",
    },
    "en": {
        "hero": """<div class="hero-content">
          <div class="hero-eyebrow"><span class="signal-dot"></span> RF-DETR / FALLGUARD <span class="hero-separator"></span> VISION ANALYTICS</div>
          <h1>Fall Event <span>Intelligence</span></h1>
          <p>Upload a complete video to inspect candidate events, semantic decisions, and keyframe evidence. Offline processing only; no continuous live monitoring.</p>
          <div class="hero-steps" aria-label="Analysis workflow">
            <span><b>01</b> Upload</span><i></i><span><b>02</b> Configure</span><i></i><span><b>03</b> Review evidence</span>
          </div>
        </div>""",
        "analyze_tab": "Analyze video",
        "status_tab": "System status",
        "guide_tab": "How to use",
        "json_tab": "Read JSON",
        "upload_heading": "### 01 / Video input",
        "video": "Upload a video or record a clip",
        "mode": "Run mode",
        "real_mode": "Real offline analysis",
        "mock_mode": "Mock workflow (demo only)",
        "settings": "02 / Inference setup",
        "settings_mock": "**Mock workflow selected** · No video is needed. The detector, semantic provider, and checkpoint are not used in this mode.",
        "settings_ready": "**Configuration check passed** · {model} · {provider}. Upload a video to run; model loading is verified during execution.",
        "settings_need_weights": "**A matching {model} checkpoint is required** · The configured checkpoint is for {configured}. Enter a local fine-tuned {model} checkpoint path or select {configured}.",
        "settings_missing_weights": "**Checkpoint file not found** · Check the local path you entered.",
        "settings_cloud_consent": "**Cloud consent required** · To use cloud semantic review, select the keyframe sharing consent option below.",
        "settings_invalid": "**Configuration cannot run yet** · {reason}",
        "settings_no_semantic": "Semantic review is off; results will not include a semantic model decision.",
        "settings_local_semantic": "Keyframes are reviewed by local Qwen and are not sent to a cloud service.",
        "settings_mock_semantic": "Semantic decisions are simulated and cannot measure accuracy.",
        "settings_cloud_semantic": "Keyframes will be sent to the selected cloud service.",
        "model": "Detector model",
        "weights": "Local checkpoint path (optional)",
        "weights_placeholder": "Leave blank to use the configured checkpoint",
        "weights_required": "Local fine-tuned {model} checkpoint (required)",
        "weights_required_placeholder": "Enter a local checkpoint matching {model}",
        "provider": "Semantic review",
        "consent": "I consent to sending selected person keyframes to the chosen cloud service",
        "run": "Run analysis  →",
        "run_mock": "Run mock demo  →",
        "result_heading": "### 03 / Analysis output",
        "summary_empty": "**Awaiting analysis**\n\nUpload a video and run the analysis. Candidate events are clips for review, not fall alerts.",
        "gallery": "Event keyframes (event and time order)",
        "download": "Download result JSON",
        "details": "View raw structured result",
        "output": "Raw result JSON",
        "interpret_heading": "#### Event evidence reading",
        "json_heading": "### 04 / Read a result JSON",
        "json_intro": "Upload a result.json generated by this demo. The file is parsed locally without a cloud model call.",
        "json_file": "Choose result.json",
        "json_button": "Interpret file  →",
        "json_details": "View uploaded raw JSON",
        "json_raw": "Uploaded file contents",
        "status_heading": "### Local system status",
        "status_intro": "Model, GPU, and dataset readiness on this computer. Diagnostics do not run training or paid API calls.",
        "status_details": "View detailed diagnostics",
        "models": "Models and checkpoints",
        "gpu": "GPU and CUDA",
        "datasets": "Datasets",
        "training": "Training and validation readiness",
        "api": "API key configuration",
        "refresh": "Refresh status",
        "guide_heading": "### How to use",
        "guide": "1. Upload a local video or record a clip; keep “Real offline analysis” selected.\n2. Check the detector and semantic review settings, then select “Run analysis”.\n3. Read the result explanation, then inspect candidate keyframes; download the JSON to keep a record. Use “Read JSON” for an existing result.json.\n\n**Notes:** The mock workflow checks the interface only and cannot measure accuracy. Model results on new videos still need human review. Formal evaluation uses frozen data, labels, model, and scoring code; a single upload here is not an independent test. Cloud providers may receive keyframes only after explicit selection and consent.",
        "provider_choices": [
            ("Local Qwen", "local_qwen"),
            ("No semantic review", "none"),
            ("Mock semantic review", "mock"),
            ("OpenAI cloud", "openai"),
            ("DeepSeek cloud", "deepseek"),
        ],
        "result_error": "**Processing failed**",
        "result_alert": "**Fall alert detected**",
        "result_clear": "**No fall alert**",
        "result_mock": "**Mock workflow complete** · This result cannot be used to measure accuracy.",
        "result_counts": "Frames processed: {frames} · Candidate events: {events} · Final alerts: {alerts}",
        "result_caution": "Candidate events are clips selected for review; they are not confirmed falls.",
    },
}


APP_CSS = Path(__file__).with_name("tech_theme.css").read_text(encoding="utf-8")


def available_provider_choices(config: AppConfig, language: str) -> list[tuple[str, str]]:
    """Expose semantic options that the loaded configuration can actually run."""
    labels = {
        value: label for label, value in UI_TEXT.get(language, UI_TEXT["zh"])["provider_choices"]
    }
    available = {"none"}
    configured = config.semantic.provider
    if (
        configured == "local_qwen"
        or (configured == "mock" and config.semantic.allow_mock)
        or (
            configured in {"openai", "deepseek"}
            and config.semantic.model
            and config.semantic.allow_cloud_images
        )
    ):
        available.add(configured)
    order = (configured, "none")
    return [(labels[value], value) for value in dict.fromkeys(order) if value in available]


def settings_status(
    config: AppConfig,
    language: str,
    mode: str,
    model_variant: str,
    provider: str,
    weights_path: str,
    consent: bool,
) -> tuple[str, bool]:
    """Return immediate, actionable feedback for the selected UI settings."""
    t = UI_TEXT.get(language, UI_TEXT["zh"])
    if mode == "MOCK engineering demo":
        return t["settings_mock"], True
    if provider not in {value for _, value in available_provider_choices(config, language)}:
        return t["settings_invalid"].format(reason="Unavailable semantic provider"), False
    if model_variant != config.detector.model_variant and not weights_path.strip():
        return t["settings_need_weights"].format(
            model=model_variant, configured=config.detector.model_variant
        ), False
    if weights_path.strip() and not Path(weights_path.strip()).is_file():
        return t["settings_missing_weights"], False
    try:
        resolve_real_config(config, model_variant, weights_path, provider)
    except ConfigurationError as exc:
        return t["settings_invalid"].format(reason=html.escape(str(exc))), False
    if provider in {"openai", "deepseek"} and not consent:
        return t["settings_cloud_consent"], False
    provider_label = {value: label for label, value in t["provider_choices"]}[provider]
    provider_detail = {
        "none": t["settings_no_semantic"],
        "local_qwen": t["settings_local_semantic"],
        "mock": t["settings_mock_semantic"],
        "openai": t["settings_cloud_semantic"],
        "deepseek": t["settings_cloud_semantic"],
    }[provider]
    return (
        t["settings_ready"].format(model=model_variant, provider=provider_label)
        + "\n\n"
        + provider_detail,
        True,
    )


def summarize_output(output: dict[str, Any] | None, language: str) -> str:
    """Summarize the alert outcome without treating candidates as confirmed falls."""
    t = UI_TEXT.get(language, UI_TEXT["zh"])
    if not output:
        return t["summary_empty"]
    if "error" in output:
        return f"{t['result_error']} · {html.escape(str(output['error']))}"
    if output.get("mode") == "MOCK":
        heading = t["result_mock"]
    else:
        heading = (
            t["result_alert"]
            if any(alert.get("should_alert") for alert in output.get("alerts", []))
            else t["result_clear"]
        )
    count = t["result_counts"].format(
        frames=output.get("frames", "—"),
        events=len(output.get("events", [])),
        alerts=sum(bool(alert.get("should_alert")) for alert in output.get("alerts", [])),
    )
    return f"{heading}\n\n{count}\n\n{t['result_caution']}"


def source_video_info(path: Path) -> dict[str, str]:
    """Identify the local input used by an exported result."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def persist_result(output: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    import json

    run_dir.mkdir(parents=True, exist_ok=True)
    target = run_dir.resolve() / "result.json"
    output["result_json"] = str(target)
    target.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def present_result(
    output: dict[str, Any], language: str = "en"
) -> tuple[list[tuple[str, str]], str | None]:
    """Expose only retained images and reports belonging to a local demo run."""
    result_path = output.get("result_json")
    if not result_path:
        return [], None
    target = Path(result_path).resolve()
    allowed = (Path("artifacts/gradio").resolve(), Path("artifacts/gradio-mock").resolve())
    if target.name != "result.json" or not any(target.is_relative_to(root) for root in allowed):
        return [], None
    if not target.is_file():
        return [], None
    images: list[tuple[str, str]] = []

    chinese = language == "zh"
    role_names = {"before": "事前", "during": "事中", "after": "事后"}

    def add_scene(role: str, metadata: dict[str, Any], track_id: int) -> None:
        path_value = metadata.get(f"five_view_{role}_path")
        if metadata.get("five_view_status") != "verified" or not path_value:
            return
        path = Path(path_value).resolve()
        if path.is_file() and path.is_relative_to(target.parent):
            count = metadata.get("context_view_count", 5)
            caption = (
                f"轨迹 {track_id} · {role_names.get(role, role)}全景 · {count} 视图"
                if chinese
                else f"Track {track_id} · scene {role} · {count}-view"
            )
            images.append((str(path), caption))

    for event in output.get("events", []):
        metadata = event.get("metadata", {})
        add_scene("before", metadata, event["track_id"])
        for view in event.get("keyframes", []):
            reference = view.get("person_crop") or view.get("full_frame")
            if not reference or not reference.get("retained", True):
                continue
            path = Path(reference["path"]).resolve()
            if path.is_file() and path.is_relative_to(target.parent):
                caption = (
                    f"轨迹 {event['track_id']} · {role_names.get(view['role'], view['role'])} · "
                    f"第 {view['frame_id']} 帧 · {view['timestamp_seconds']:.2f} 秒"
                    if chinese
                    else f"Track {event['track_id']} · {view['role']} · "
                    f"frame {view['frame_id']} · {view['timestamp_seconds']:.2f}s"
                )
                images.append((str(path), caption))
        add_scene("after", metadata, event["track_id"])
    return images, str(target)


def resolve_real_config(
    base_config: AppConfig, model_variant: str, weights_path: str, provider: str
) -> AppConfig:
    """Resolve UI overrides without dropping the configured checkpoint or privacy gate."""
    if model_variant not in {"nano", "small"}:
        raise ConfigurationError("Choose nano or small as the RF-DETR variant.")
    config = base_config.model_copy(deep=True)
    config.semantic = config.semantic.model_validate(
        {**config.semantic.model_dump(), "provider": provider}
    )
    override = weights_path.strip()
    if override:
        weights = Path(override)
    elif config.detector.weights_path is not None:
        if model_variant != config.detector.model_variant:
            raise ConfigurationError(
                f"The configured checkpoint is for {config.detector.model_variant}; "
                f"supply a matching {model_variant} checkpoint or select the configured variant."
            )
        weights = config.detector.weights_path
    elif config.detector.mode.value == "person_only":
        weights = Path(f"weights/official/rf-detr-{model_variant}.pth")
    else:
        raise ConfigurationError("Posture detection requires a fine-tuned checkpoint path.")
    official_names = {"rf-detr-nano.pth": "nano", "rf-detr-small.pth": "small"}
    weight_variant = official_names.get(weights.name)
    if weight_variant is not None and weight_variant != model_variant:
        raise ConfigurationError(
            f"Selected {model_variant}, but {weights.name} is {weight_variant}."
        )
    if weight_variant is not None and config.detector.mode.value != "person_only":
        raise ConfigurationError(
            "Official COCO weights require person_only mode; posture mode needs fine-tuned weights."
        )
    if not weights.is_file():
        raise ConfigurationError(
            f"Checkpoint does not exist: {weights}. No weights were downloaded."
        )
    config.detector = config.detector.model_copy(
        update={
            "model_variant": model_variant,
            "weights_path": weights,
            "allow_weight_download": False,
        }
    )
    if provider in {"openai", "deepseek"} and (
        not config.semantic.model or base_config.semantic.provider != provider
    ):
        raise ConfigurationError(
            f"Load a configuration for {provider} with its own semantic.model before selecting it."
        )
    if provider == "local_qwen" and (
        config.semantic.local_model_path is None or not config.semantic.local_model_path.is_dir()
    ):
        raise ConfigurationError(
            "Configure semantic.local_model_path as an existing model directory."
        )
    return config


def build_app(config_path: str = "configs/profiles/development.yaml") -> Any:
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Gradio UI is optional; install .[ui]") from exc

    base_config = load_config(config_path)
    initial_providers = available_provider_choices(base_config, "zh")
    initial_provider = base_config.semantic.provider
    if initial_provider not in {value for _, value in initial_providers}:
        initial_provider = "none"

    def process(
        video_path: str | None,
        mode: str,
        provider: str,
        cloud_image_consent: bool,
        model_variant: str,
        weights_path: str,
        state: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        session = dict(state or {"events": [], "runs": 0})
        session["runs"] = int(session.get("runs", 0)) + 1
        run_id = make_session_id("gradio")
        if mode == "MOCK engineering demo":
            config = base_config.model_copy(deep=True)
            config.semantic.provider = "mock"
            config.semantic.allow_mock = True
            result = run_mock_vertical_slice(config, Path("artifacts/gradio-mock") / run_id)
            output = {
                "mode": "MOCK",
                "formal_benchmark_eligible": False,
                "events": [item.model_dump(mode="json") for item in result.events],
                "alerts": [item.model_dump(mode="json") for item in result.alerts],
            }
            session["events"] = output["events"]
            return persist_result(output, Path("artifacts/gradio-mock") / run_id), session
        if not video_path:
            return {"error": "Upload a video for real mode."}, session
        pipeline: FallGuardPipeline | None = None
        try:
            config = resolve_real_config(base_config, model_variant, weights_path, provider)
            pipeline = build_pipeline(
                config,
                with_real_frontend=True,
                keyframe_output_dir=Path("artifacts/gradio") / run_id,
                cloud_image_consent=cloud_image_consent,
            )
            assert pipeline.detector is not None
            pipeline.detector.load()
            alerts = []
            frames = 0
            video = Path(video_path)
            input_video = source_video_info(video)
            with VideoReader(
                video,
                source_id=config.runtime.source_id,
                session_id=run_id,
            ) as reader:
                for packet in reader.frames():
                    result = pipeline.process_frame(packet.image_bgr, packet.metadata)
                    frames += 1
                    alerts.extend(result.alerts)
            alerts.extend(pipeline.finish().alerts)
            output = {
                "mode": "REAL",
                "session_id": run_id,
                "frames": frames,
                "input_video": input_video,
                "semantic_provider": provider,
                "formal_benchmark_eligible": False,
                "events": [item.model_dump(mode="json") for item in pipeline.all_events()],
                "alerts": [item.model_dump(mode="json") for item in alerts],
            }
            session["events"] = output["events"]
            return persist_result(output, Path("artifacts/gradio") / run_id), session
        except Exception as exc:
            session["events"] = []
            return {"error": f"{type(exc).__name__}: {exc}"}, session
        finally:
            if pipeline is not None:
                pipeline.close()

    initial = UI_TEXT["zh"]

    def show_result(result: dict[str, Any], language: str) -> tuple[Any, Any]:
        images, report = present_result(result, language)
        return (
            gr.update(value=images, visible=bool(images)),
            gr.update(value=report, visible=bool(report)),
        )

    def show_interpretation(result: dict[str, Any] | None, language: str) -> tuple[Any, Any]:
        visible = bool(result and "error" not in result)
        return (
            gr.update(visible=visible),
            gr.update(value=interpret_result(result, language), visible=visible),
        )

    def load_imported_report(path: str | None, language: str) -> tuple[Any, Any, Any]:
        parsed = read_result_json(path)
        return parsed, interpret_result(parsed, language), parsed

    def preview_settings(
        language: str,
        mode_value: str,
        variant: str,
        provider_value: str,
        checkpoint: str,
        cloud_consent: bool,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        message, ready = settings_status(
            base_config, language, mode_value, variant, provider_value, checkpoint, cloud_consent
        )
        mock = mode_value == "MOCK engineering demo"
        cloud = provider_value in {"openai", "deepseek"} and not mock
        t = UI_TEXT.get(language, UI_TEXT["zh"])
        different_model = not mock and variant != base_config.detector.model_variant
        return (
            gr.update(value=message),
            gr.update(interactive=not mock),
            gr.update(interactive=not mock),
            gr.update(
                interactive=not mock,
                label=t["weights_required"].format(model=variant)
                if different_model
                else t["weights"],
                placeholder=t["weights_required_placeholder"].format(model=variant)
                if different_model
                else t["weights_placeholder"],
            ),
            gr.update(visible=cloud, interactive=cloud, value=cloud_consent if cloud else False),
            gr.update(value=t["run_mock"] if mock else t["run"], interactive=ready),
        )

    def translated_ui(
        language: str,
        result: dict[str, Any] | None,
        imported: dict[str, Any] | None,
        mode_value: str,
        variant: str,
        provider_value: str,
        checkpoint: str,
        cloud_consent: bool,
    ) -> list[Any]:
        t = UI_TEXT.get(language, UI_TEXT["zh"])
        images, _ = present_result(result or {}, language)
        return [
            gr.update(value=t["hero"]),
            gr.update(label=t["analyze_tab"]),
            gr.update(label=t["status_tab"]),
            gr.update(label=t["guide_tab"]),
            gr.update(label=t["json_tab"]),
            gr.update(value=t["upload_heading"]),
            gr.update(label=t["video"], elem_classes=[f"ui-{language}"]),
            gr.update(
                label=t["mode"],
                choices=[
                    (t["real_mode"], "Real offline video"),
                    (t["mock_mode"], "MOCK engineering demo"),
                ],
            ),
            gr.update(value=f"### {t['settings']}"),
            gr.update(label=t["model"]),
            gr.update(
                label=t["weights_required"].format(model=variant)
                if mode_value != "MOCK engineering demo"
                and variant != base_config.detector.model_variant
                else t["weights"],
                placeholder=t["weights_required_placeholder"].format(model=variant)
                if mode_value != "MOCK engineering demo"
                and variant != base_config.detector.model_variant
                else t["weights_placeholder"],
            ),
            gr.update(
                label=t["provider"], choices=available_provider_choices(base_config, language)
            ),
            gr.update(label=t["consent"]),
            gr.update(value=t["run_mock"] if mode_value == "MOCK engineering demo" else t["run"]),
            gr.update(value=t["result_heading"]),
            gr.update(value=summarize_output(result, language)),
            gr.update(
                value=t["interpret_heading"],
                visible=bool(result and "error" not in result),
            ),
            gr.update(
                value=interpret_result(result, language),
                visible=bool(result and "error" not in result),
            ),
            gr.update(
                label=t["gallery"],
                value=images,
                visible=bool(images),
            ),
            gr.update(label=t["download"]),
            gr.update(label=t["details"]),
            gr.update(label=t["output"]),
            gr.update(value=t["status_heading"]),
            gr.update(value=t["status_intro"]),
            gr.update(label=t["status_details"]),
            gr.update(label=t["models"]),
            gr.update(label=t["gpu"]),
            gr.update(label=t["datasets"]),
            gr.update(label=t["training"]),
            gr.update(label=t["api"]),
            gr.update(value=t["refresh"]),
            gr.update(value=t["guide_heading"]),
            gr.update(value=t["guide"]),
            gr.update(value=t["json_heading"]),
            gr.update(value=t["json_intro"]),
            gr.update(label=t["json_file"], elem_classes=[f"ui-{language}"]),
            gr.update(value=t["json_button"]),
            gr.update(value=interpret_result(imported, language)),
            gr.update(label=t["json_details"]),
            gr.update(label=t["json_raw"]),
            gr.update(
                value=settings_status(
                    base_config,
                    language,
                    mode_value,
                    variant,
                    provider_value,
                    checkpoint,
                    cloud_consent,
                )[0]
            ),
        ]

    with gr.Blocks(title="RFDETR-FallGuard", analytics_enabled=False, fill_width=True) as demo:
        with gr.Row(elem_id="language-row"):
            hero = gr.HTML(initial["hero"], elem_id="app-hero", scale=8)
            language = gr.Radio(
                choices=[("中文", "zh"), ("English", "en")],
                value="zh",
                label="语言 / Language",
                scale=1,
                min_width=180,
                elem_id="language-picker",
                elem_classes=["language-toggle"],
            )
        state = gr.State({"events": [], "runs": 0})
        imported_state = gr.State(None)
        with gr.Tabs():
            with gr.Tab(initial["analyze_tab"]) as analyze_tab:
                with gr.Column(elem_id="main-workspace"):
                    with gr.Row(elem_id="prep-workspace"):
                        with gr.Column(scale=5, min_width=340, elem_id="input-panel"):
                            upload_heading = gr.Markdown(initial["upload_heading"])
                            video = gr.Video(
                                label=initial["video"],
                                sources=["upload", "webcam"],
                                height=300,
                                elem_id="video-input",
                                elem_classes=["ui-zh"],
                            )
                        with gr.Column(scale=6, min_width=390, elem_id="settings-panel"):
                            settings = gr.Markdown(f"### {initial['settings']}")
                            with gr.Row(elem_id="config-primary"):
                                mode = gr.Radio(
                                    choices=[
                                        (initial["real_mode"], "Real offline video"),
                                        (initial["mock_mode"], "MOCK engineering demo"),
                                    ],
                                    value="Real offline video",
                                    label=initial["mode"],
                                    elem_id="mode-control",
                                )
                                model_variant = gr.Radio(
                                    choices=["nano", "small"],
                                    value=base_config.detector.model_variant,
                                    label=initial["model"],
                                    elem_id="model-control",
                                )
                            with gr.Row(elem_id="config-secondary"):
                                provider = gr.Dropdown(
                                    choices=initial_providers,
                                    value=initial_provider,
                                    label=initial["provider"],
                                    elem_id="provider-control",
                                )
                                weights_path = gr.Textbox(
                                    value="",
                                    placeholder=initial["weights_placeholder"],
                                    label=initial["weights"],
                                    elem_id="weights-control",
                                )
                            consent = gr.Checkbox(
                                value=False,
                                label=initial["consent"],
                                visible=initial_provider in {"openai", "deepseek"},
                                elem_id="consent-control",
                            )
                            first_status, first_ready = settings_status(
                                base_config,
                                "zh",
                                "Real offline video",
                                base_config.detector.model_variant,
                                initial_provider,
                                "",
                                False,
                            )
                            settings_feedback = gr.Markdown(
                                first_status, elem_id="settings-feedback"
                            )
                            run = gr.Button(
                                initial["run"],
                                variant="primary",
                                interactive=first_ready,
                                elem_id="run-analysis",
                            )
                    with gr.Column(elem_id="output-panel"):
                        result_heading = gr.Markdown(initial["result_heading"])
                        summary = gr.Markdown(initial["summary_empty"], elem_id="result-summary")
                        interpret_heading = gr.Markdown(
                            initial["interpret_heading"],
                            visible=False,
                        )
                        interpretation = gr.HTML(visible=False, elem_id="event-interpretation")
                        gallery = gr.Gallery(
                            label=initial["gallery"],
                            columns=3,
                            height="auto",
                            visible=False,
                        )
                        result_file = gr.File(
                            label=initial["download"],
                            interactive=False,
                            visible=False,
                        )
                        with gr.Accordion(initial["details"], open=False) as details:
                            output = gr.JSON(label=initial["output"])

                # Keep /process first and its six public inputs unchanged for existing clients.
                run.click(
                    process,
                    inputs=[
                        video,
                        mode,
                        provider,
                        consent,
                        model_variant,
                        weights_path,
                        state,
                    ],
                    outputs=[output, state],
                    concurrency_limit=1,
                    concurrency_id="local-models",
                    api_name="process",
                ).then(
                    show_result,
                    inputs=[output, language],
                    outputs=[gallery, result_file],
                ).then(
                    summarize_output,
                    inputs=[output, language],
                    outputs=summary,
                ).then(
                    show_interpretation,
                    inputs=[output, language],
                    outputs=[interpret_heading, interpretation],
                )
                # Preserve the existing one-argument presentation API.
                legacy_present = gr.Button(visible=False)
                legacy_present.click(
                    present_result,
                    inputs=output,
                    outputs=[gallery, result_file],
                    api_name="present_result",
                )
                for control in (mode, model_variant, provider, weights_path, consent):
                    control.change(
                        preview_settings,
                        inputs=[language, mode, model_variant, provider, weights_path, consent],
                        outputs=[
                            settings_feedback,
                            model_variant,
                            provider,
                            weights_path,
                            consent,
                            run,
                        ],
                        # Gradio 6 still honors api_name=False (private endpoint);
                        # its type stub only declares str | None.
                        api_name=False,  # type: ignore[arg-type]
                    )

            with gr.Tab(initial["status_tab"]) as status_tab:
                with gr.Group(elem_id="status-panel"):
                    status_heading = gr.Markdown(initial["status_heading"])
                    status_intro = gr.Markdown(initial["status_intro"])
                    refresh_status = gr.Button(initial["refresh"])
                    with gr.Accordion(initial["status_details"], open=False) as status_details:
                        with gr.Row():
                            model_status = gr.JSON(
                                value=lambda: environment_status()["models"],
                                label=initial["models"],
                            )
                            gpu_status = gr.JSON(
                                value=lambda: environment_status()["cuda"],
                                label=initial["gpu"],
                            )
                        with gr.Row():
                            dataset_status = gr.JSON(
                                value=lambda: environment_status()["datasets"],
                                label=initial["datasets"],
                            )
                            training_status = gr.JSON(
                                value=lambda: {
                                    "fallen_person": environment_status()["datasets"][
                                        "fallen_person"
                                    ],
                                    "fine_tuned_checkpoints": environment_status()["models"][
                                        "fine_tuned_checkpoints"
                                    ],
                                    "validation": environment_status()["validation"],
                                },
                                label=initial["training"],
                            )
                        api_status = gr.JSON(
                            value=lambda: environment_status()["api_keys"], label=initial["api"]
                        )

                def refresh_all_status() -> tuple[Any, Any, Any, Any, Any]:
                    current = environment_status()
                    training = {
                        "fallen_person": current["datasets"]["fallen_person"],
                        "fine_tuned_checkpoints": current["models"]["fine_tuned_checkpoints"],
                        "validation": current["validation"],
                    }
                    return (
                        current["models"],
                        current["cuda"],
                        current["datasets"],
                        training,
                        current["api_keys"],
                    )

                refresh_status.click(
                    refresh_all_status,
                    outputs=[model_status, gpu_status, dataset_status, training_status, api_status],
                )

            with gr.Tab(initial["guide_tab"]) as guide_tab, gr.Group(elem_id="guide-panel"):
                guide_heading = gr.Markdown(initial["guide_heading"])
                guide = gr.Markdown(initial["guide"])

            with gr.Tab(initial["json_tab"]) as json_tab:
                with gr.Group(elem_id="json-panel"):
                    json_heading = gr.Markdown(initial["json_heading"])
                    json_intro = gr.Markdown(initial["json_intro"])
                    with gr.Row(elem_id="json-actions"):
                        json_file = gr.File(
                            label=initial["json_file"],
                            file_types=[".json"],
                            type="filepath",
                            height=140,
                            elem_id="json-file",
                            elem_classes=["ui-zh"],
                        )
                        json_button = gr.Button(
                            initial["json_button"],
                            variant="primary",
                            elem_id="json-run",
                        )
                    imported_view = gr.HTML(elem_id="imported-result")
                    with gr.Accordion(initial["json_details"], open=False) as json_details:
                        imported_raw = gr.JSON(label=initial["json_raw"])
                json_button.click(
                    load_imported_report,
                    inputs=[json_file, language],
                    outputs=[imported_state, imported_view, imported_raw],
                    # Private endpoint; see the note on the preview listener above.
                    api_name=False,  # type: ignore[arg-type]
                )

        language.change(
            translated_ui,
            inputs=[
                language,
                output,
                imported_state,
                mode,
                model_variant,
                provider,
                weights_path,
                consent,
            ],
            outputs=[
                hero,
                analyze_tab,
                status_tab,
                guide_tab,
                json_tab,
                upload_heading,
                video,
                mode,
                settings,
                model_variant,
                weights_path,
                provider,
                consent,
                run,
                result_heading,
                summary,
                interpret_heading,
                interpretation,
                gallery,
                result_file,
                details,
                output,
                status_heading,
                status_intro,
                status_details,
                model_status,
                gpu_status,
                dataset_status,
                training_status,
                api_status,
                refresh_status,
                guide_heading,
                guide,
                json_heading,
                json_intro,
                json_file,
                json_button,
                imported_view,
                json_details,
                imported_raw,
                settings_feedback,
            ],
            api_name="set_language",
        )
    return demo


def main() -> None:
    import argparse

    import gradio as gr

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/profiles/development.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.config).launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Base(
            primary_hue=gr.themes.colors.cyan,
            neutral_hue=gr.themes.colors.slate,
        ),
        css=INTERPRETER_CSS + APP_CSS,
    )


if __name__ == "__main__":
    main()
