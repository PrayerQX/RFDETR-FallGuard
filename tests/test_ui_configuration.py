from __future__ import annotations

import pytest

from app.gradio_app import available_provider_choices, resolve_real_config, settings_status
from fallguard.exceptions import ConfigurationError


@pytest.fixture
def configured(development_config, tmp_path):
    config = development_config.model_copy(deep=True)
    checkpoint = tmp_path / "fine-tuned.pth"
    checkpoint.write_bytes(b"configuration test only")
    config.detector.weights_path = checkpoint
    return config


@pytest.mark.unit
def test_blank_ui_override_preserves_configured_checkpoint(configured) -> None:
    result = resolve_real_config(configured, "small", "  ", "none")
    assert result.detector.weights_path == configured.detector.weights_path
    assert result.semantic.provider == "none"
    assert configured.semantic.provider == "mock"
    assert result.detector.allow_weight_download is False


@pytest.mark.unit
def test_ui_requires_matching_checkpoint_when_variant_changes(configured) -> None:
    with pytest.raises(ConfigurationError, match="configured checkpoint is for small"):
        resolve_real_config(configured, "nano", "", "none")


@pytest.mark.unit
def test_ui_accepts_an_explicit_local_checkpoint(configured, tmp_path) -> None:
    checkpoint = tmp_path / "nano-fine-tuned.pth"
    checkpoint.write_bytes(b"configuration test only")
    result = resolve_real_config(configured, "nano", str(checkpoint), "none")
    assert result.detector.model_variant == "nano"
    assert result.detector.weights_path == checkpoint


@pytest.mark.unit
def test_ui_reports_missing_checkpoint_before_constructing_models(configured, tmp_path) -> None:
    with pytest.raises(ConfigurationError, match="Checkpoint does not exist"):
        resolve_real_config(configured, "small", str(tmp_path / "absent.pth"), "none")


@pytest.mark.unit
def test_ui_does_not_reuse_another_providers_model_name(configured) -> None:
    with pytest.raises(ConfigurationError, match=r"own semantic\.model"):
        resolve_real_config(configured, "small", "", "openai")


@pytest.mark.unit
def test_ui_preserves_the_configured_cloud_image_gate(configured) -> None:
    configured.semantic.provider = "openai"
    configured.semantic.model = "configured-test-model"
    configured.semantic.allow_cloud_images = False
    result = resolve_real_config(configured, "small", "", "openai")
    assert result.semantic.allow_cloud_images is False
    assert available_provider_choices(configured, "zh") == [("不做语义复核", "none")]


@pytest.mark.unit
def test_settings_expose_only_configured_semantic_providers(configured) -> None:
    configured.semantic.provider = "local_qwen"
    choices = available_provider_choices(configured, "zh")
    assert choices == [("本地 Qwen", "local_qwen"), ("不做语义复核", "none")]


@pytest.mark.unit
def test_settings_require_matching_checkpoint_before_running(configured) -> None:
    message, ready = settings_status(
        configured, "zh", "Real offline video", "nano", "none", "", False
    )
    assert not ready and "nano" in message and "small" in message
    message, ready = settings_status(
        configured, "en", "MOCK engineering demo", "nano", "none", "", False
    )
    assert ready and "Mock workflow" in message


@pytest.mark.integration
def test_language_control_exposes_both_languages_without_a_dropdown() -> None:
    pytest.importorskip("gradio")
    from app.gradio_app import build_app

    app = build_app()
    try:
        controls = [
            component
            for component in app.blocks.values()
            if getattr(component, "elem_id", None) == "language-picker"
        ]
        assert len(controls) == 1
        control = controls[0]
        assert type(control).__name__ == "Radio"
        assert [value for _, value in control.choices] == ["zh", "en"]
        assert control.value == "zh"
    finally:
        app.close()


@pytest.mark.unit
def test_ui_rejects_official_weights_in_posture_mode(configured, tmp_path) -> None:
    from fallguard.schemas import DetectionMode

    configured.detector.mode = DetectionMode.POSTURE_MULTICLASS
    with pytest.raises(ConfigurationError, match="Official COCO weights require person_only"):
        resolve_real_config(configured, "small", str(tmp_path / "rf-detr-small.pth"), "none")


@pytest.mark.integration
def test_ui_returns_pipeline_configuration_errors_as_structured_results(
    configured, monkeypatch
) -> None:
    pytest.importorskip("gradio")
    import app.gradio_app as module

    monkeypatch.setattr(module, "load_config", lambda _: configured)

    def unavailable(*args, **kwargs):
        raise ConfigurationError("test missing optional dependency")

    monkeypatch.setattr(module, "build_pipeline", unavailable)
    app = module.build_app()
    try:
        output, state = app.fns[0].fn(
            "clip.mp4", "Real offline video", "none", False, "small", "", None
        )
        assert "test missing optional dependency" in output["error"]
        assert state["runs"] == 1
    finally:
        app.close()


@pytest.mark.integration
def test_mock_ui_result_exports_and_gallery_are_isolated(monkeypatch, tmp_path) -> None:
    pytest.importorskip("gradio")
    from pathlib import Path

    import app.gradio_app as module

    config = module.load_config("configs/profiles/development.yaml")
    monkeypatch.setattr(module, "load_config", lambda _: config)
    monkeypatch.chdir(tmp_path)
    app = module.build_app()
    try:
        first, state = app.fns[0].fn(
            None, "MOCK engineering demo", "mock", False, "small", "", None
        )
        second, state = app.fns[0].fn(
            None, "MOCK engineering demo", "mock", False, "small", "", state
        )
        images, report = module.present_result(second)
        assert state["runs"] == 2
        assert first["result_json"] != second["result_json"]
        assert len(images) == 3
        assert all(Path(path).is_relative_to(Path(report).parent) for path, _ in images)
        assert Path(report).is_file()
        assert module.present_result({"result_json": str(tmp_path / "private.json")}) == ([], None)
        assert module.present_result({"error": "bad video"}) == ([], None)
    finally:
        app.close()


def test_gallery_includes_verified_scene_context_in_order_and_blocks_other_paths(
    monkeypatch, tmp_path
) -> None:
    from app.gradio_app import present_result

    monkeypatch.chdir(tmp_path)
    run = tmp_path / "artifacts/gradio/run"
    run.mkdir(parents=True)
    report = run / "result.json"
    report.write_text("{}", encoding="utf-8")
    first, middle, last = (run / name for name in ("first.jpg", "middle.jpg", "last.jpg"))
    for image in (first, middle, last):
        image.write_bytes(b"image")
    event = {
        "track_id": 1,
        "metadata": {
            "five_view_status": "verified",
            "five_view_before_path": str(first),
            "five_view_after_path": str(last),
        },
        "keyframes": [
            {
                "role": "during",
                "frame_id": 10,
                "timestamp_seconds": 1,
                "person_crop": {"path": str(middle)},
            }
        ],
    }
    images, _ = present_result({"result_json": str(report), "events": [event]})
    assert [path for path, _ in images] == list(map(str, (first, middle, last)))
    chinese_images, _ = present_result(
        {"result_json": str(report), "events": [event]}, language="zh"
    )
    assert [path for path, _ in chinese_images] == [path for path, _ in images]
    assert [
        next(role for role in ("事前", "事中", "事后") if role in caption)
        for _, caption in chinese_images
    ] == ["事前", "事中", "事后"]
    event["metadata"]["five_view_after_path"] = str(tmp_path / "outside.jpg")
    (tmp_path / "outside.jpg").write_bytes(b"image")
    images, _ = present_result({"result_json": str(report), "events": [event]})
    assert [path for path, _ in images] == list(map(str, (first, middle)))


def test_source_video_info_records_local_path_and_content_hash(tmp_path) -> None:
    import hashlib

    from app.gradio_app import source_video_info

    video = tmp_path / "片段.mp4"
    video.write_bytes(b"video identity test")
    info = source_video_info(video)
    assert info == {
        "path": str(video.resolve()),
        "sha256": hashlib.sha256(b"video identity test").hexdigest(),
    }


def test_ui_summary_does_not_present_candidates_as_confirmed_falls() -> None:
    from app.gradio_app import summarize_output

    result = {
        "mode": "REAL",
        "frames": 200,
        "events": [{"event_id": "candidate-1"}],
        "alerts": [{"should_alert": False}],
    }
    chinese = summarize_output(result, "zh")
    english = summarize_output(result, "en")
    assert "未产生跌倒告警" in chinese and "候选事件：1" in chinese  # noqa: RUF001
    assert "No fall alert" in english and "Candidate events: 1" in english
    assert "<script>" not in summarize_output({"error": "<script>"}, "en")


@pytest.mark.integration
def test_ui_rejects_a_corrupted_video_and_closes_pipeline(configured, monkeypatch, tmp_path):
    pytest.importorskip("gradio")
    import app.gradio_app as module

    class FakeDetector:
        def load(self):
            pass

    class FakePipeline:
        detector = FakeDetector()
        closed = False

        def close(self):
            self.closed = True

    fake = FakePipeline()
    monkeypatch.setattr(module, "load_config", lambda _: configured)
    monkeypatch.setattr(module, "build_pipeline", lambda *args, **kwargs: fake)
    invalid = tmp_path / "corrupt.mp4"
    invalid.write_bytes(b"not a real video")
    app = module.build_app()
    try:
        output, _ = app.fns[0].fn(
            str(invalid), "Real offline video", "none", False, "small", "", None
        )
        assert "cannot open video" in output["error"]
        assert fake.closed
    finally:
        app.close()
