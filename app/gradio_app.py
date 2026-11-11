"""Session-scoped Gradio prototype with explicit real/mock and privacy boundaries."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from fallguard.config import AppConfig, load_config
from fallguard.exceptions import ConfigurationError
from fallguard.factory import build_pipeline
from fallguard.mock_run import run_mock_vertical_slice
from fallguard.pipeline import FallGuardPipeline
from fallguard.session import make_session_id
from fallguard.status import environment_status
from fallguard.video import VideoReader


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


def present_result(output: dict[str, Any]) -> tuple[list[tuple[str, str]], str | None]:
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

    def add_scene(role: str, metadata: dict[str, Any], track_id: int) -> None:
        path_value = metadata.get(f"five_view_{role}_path")
        if metadata.get("five_view_status") != "verified" or not path_value:
            return
        path = Path(path_value).resolve()
        if path.is_file() and path.is_relative_to(target.parent):
            count = metadata.get("context_view_count", 5)
            images.append((str(path), f"Track {track_id} · scene {role} · {count}-view"))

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
                    f"Track {event['track_id']} · {view['role']} · "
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

    with gr.Blocks(title="RFDETR-FallGuard", analytics_enabled=False) as demo:
        gr.Markdown(
            "# RFDETR-FallGuard\n"
            "上传视频是离线处理; 本原型不把上传称为持续实时监控。"
            "云端关键帧发送需要显式选择和隐私同意。"
        )
        state = gr.State({"events": [], "runs": 0})
        with gr.Tabs():
            with gr.Tab("Pipeline Demo"):
                video = gr.Video(
                    label="Uploaded video / recorded clip", sources=["upload", "webcam"]
                )
                mode = gr.Radio(
                    choices=["MOCK engineering demo", "Real offline video"],
                    value="MOCK engineering demo",
                    label="Run mode",
                )
                model_variant = gr.Radio(
                    choices=["nano", "small"],
                    value=base_config.detector.model_variant,
                    label="RF-DETR variant",
                )
                weights_path = gr.Textbox(
                    value="",
                    placeholder="Blank uses the checkpoint in the selected configuration",
                    label="Local weights path (optional override)",
                )
                provider = gr.Dropdown(
                    choices=["none", "mock", "local_qwen", "openai", "deepseek"],
                    value=base_config.semantic.provider,
                    label="Semantic provider",
                )
                consent = gr.Checkbox(
                    value=False,
                    label=(
                        "I explicitly consent to sending selected person keyframes to the "
                        "cloud provider"
                    ),
                )
                run = gr.Button("Run selected mode")
                output = gr.JSON(label="Structured result")
                gallery = gr.Gallery(
                    label="事件关键帧 (按事件、时间排序)", columns=3, height="auto"
                )
                result_file = gr.File(label="下载本次结果 JSON", interactive=False)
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
                ).then(present_result, inputs=output, outputs=[gallery, result_file])
            with gr.Tab("Models & GPU"):
                model_status = gr.JSON(value=lambda: environment_status()["models"])
                gpu_status = gr.JSON(value=lambda: environment_status()["cuda"])
                refresh_models = gr.Button("Refresh model/GPU status")
                refresh_models.click(
                    lambda: (environment_status()["models"], environment_status()["cuda"]),
                    outputs=[model_status, gpu_status],
                )
                gr.Markdown(
                    "Smoke reports are real single-image GPU checks, not formal accuracy "
                    "benchmarks."
                )
            with gr.Tab("Datasets & Protocol"):
                dataset_status = gr.JSON(value=lambda: environment_status()["datasets"])
                refresh_datasets = gr.Button("Refresh dataset status")
                refresh_datasets.click(
                    lambda: environment_status()["datasets"], outputs=dataset_status
                )
                gr.Markdown(
                    "Every formal protocol is subject-isolated. GMDCSA-24 retains its historical "
                    "S1-S2/S3/S4 evidence; Figshare-Fall29 provides fresh development, validation, "
                    "and locked-test subject groups. Clip labels alone do not justify detection "
                    "delay claims."
                )
            with gr.Tab("Training & Thresholds"):
                training_status = gr.JSON(
                    value=lambda: {
                        "fallen_person": environment_status()["datasets"]["fallen_person"],
                        "fine_tuned_checkpoints": environment_status()["models"][
                            "fine_tuned_checkpoints"
                        ],
                        "validation": environment_status()["validation"],
                    }
                )
                refresh_training = gr.Button("Refresh training/threshold status")
                refresh_training.click(
                    lambda: {
                        "fallen_person": environment_status()["datasets"]["fallen_person"],
                        "fine_tuned_checkpoints": environment_status()["models"][
                            "fine_tuned_checkpoints"
                        ],
                        "validation": environment_status()["validation"],
                    },
                    outputs=training_status,
                )
                gr.Markdown(
                    "The UI reports training/validation readiness. Training is intentionally run "
                    "from the audited CLI so logs, checkpoint hashes, and exact parameters remain "
                    "reproducible."
                )
            with gr.Tab("API Configuration"):
                api_status = gr.JSON(value=lambda: environment_status()["api_keys"])
                refresh_api = gr.Button("Validate local API-key configuration")
                refresh_api.click(lambda: environment_status()["api_keys"], outputs=api_status)
                gr.Markdown(
                    "Only environment-variable presence is checked. Values are never displayed, "
                    "and this tab performs no network or paid API call."
                )
        gr.Markdown("MOCK results are not experiment metrics.")
    return demo


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/profiles/development.yaml")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_app(args.config).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
