"""Isolated checks for camera classification, model sharing and structured fallback."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from app.camera_review import FAST, STANDARD, camera_profile
from fallguard.exceptions import ProviderUnavailableError
from fallguard.schemas import FallEvent, ImageRef, SemanticReviewRequest
from fallguard.semantic.providers.local_qwen import (
    LocalQwenProvider,
    camera_payload,
    camera_tokens,
    classify_camera,
)
from fallguard.semantic.router import SemanticReviewRouter


class Tokens:
    @staticmethod
    def encode(text, add_special_tokens=False):
        return list(text.encode())

    @staticmethod
    def decode(ids):
        return bytes(ids).decode()


def request_for_camera(path):
    event = FallEvent(source_id="cam", session_id="s", track_id=2, start_frame=1, start_time=0.1)
    ref = ImageRef(path=path, sha256="0" * 64, width=20, height=20, kind="person_crop")
    return SemanticReviewRequest(event=event, image_refs=[ref, ref, ref], text_context="test")


def test_fast_is_opt_out_and_does_not_mutate_recorded_windows(monkeypatch, development_config):
    monkeypatch.delenv("FALLGUARD_CAMERA_PROFILE", raising=False)
    assert camera_profile() is FAST
    prior = development_config.model_copy(deep=True)
    recorded = development_config.model_copy(deep=True)
    STANDARD.configure(recorded)
    FAST.configure(development_config)
    assert recorded == prior
    assert development_config.event.after_offset_seconds == FAST.core_after_s
    assert recorded.event.after_offset_seconds == 1.0 and STANDARD.scene_after_s == 1.5
    monkeypatch.setenv("FALLGUARD_CAMERA_PROFILE", " standard ")
    assert camera_profile() is STANDARD
    monkeypatch.setenv("FALLGUARD_CAMERA_PROFILE", "typo")
    with pytest.raises(ValueError, match="FALLGUARD_CAMERA_PROFILE"):
        camera_profile()


def test_label_contract():
    assert camera_tokens(Tokens())[1] == list(b"fnu")
    for raw in ("", "falling", " FALL", "unknown", '{"decision":"fall"', "not_fall/uncertain"):
        assert camera_payload(raw, 3) is None
    assert camera_payload("fall", 0) is None
    for label in ("fall", "not_fall", "uncertain"):
        result = camera_payload(label, 5)
        assert result.decision == label
        assert result.confidence is None and result.model_recommends_alert is None


def test_refuse_tokenizer_that_cannot_round_trip():
    class Bad(Tokens):
        @staticmethod
        def decode(ids):
            return "not_fall"

    assert camera_tokens(Bad()) is None


def test_no_label_or_missing_image_falls_back_to_full_schema(tmp_path, monkeypatch):
    provider = LocalQwenProvider(tmp_path)
    monkeypatch.setattr(provider, "load", lambda: None)
    calls = []

    def generate(request, prompt, limit):
        calls.append(limit)
        return (
            ("", 135, 0)
            if limit is None
            else (
                json.dumps(
                    {"decision": "not_fall", "reason": "controlled motion", "confidence": 0.7}
                ),
                130,
                25,
            )
        )

    monkeypatch.setattr(provider, "_generate", generate)
    req = request_for_camera(tmp_path / "frame.jpg")
    out = provider.review_camera(req)
    assert calls == [None, 512] and out.fallback_reason
    assert out.input_tokens == 265 and out.output_tokens == 25 and out.decision == "not_fall"
    calls.clear()
    assert provider.review(req).confidence == 0.7 and calls == [512]
    calls.clear()
    assert provider.review_camera(req.model_copy(update={"image_refs": []})).input_mode == "text"
    assert calls == [512]
    monkeypatch.setattr(provider, "_generate", lambda *a: ('{"decision":"fall"', 2, 2))
    with pytest.raises(ProviderUnavailableError):
        provider.review_camera(req)


def test_camera_and_file_share_only_one_model_and_lock(tmp_path, development_config, monkeypatch):
    pytest.importorskip("fastapi")
    from app.live_monitor import GuardedRouter

    config = development_config.semantic.model_copy(update={"provider": "local_qwen"})
    provider = LocalQwenProvider(tmp_path)
    router = GuardedRouter(SemanticReviewRouter(config, {"local_qwen": provider}))
    assert router.camera_router(STANDARD) is router
    camera = router.camera_router(FAST)
    assert camera.lock is router.lock
    assert camera.providers["local_qwen"].owner is router.providers["local_qwen"]
    calls = []
    monkeypatch.setattr(provider, "load", lambda: None)

    def generate(request, prompt, limit):
        assert router.lock.locked()
        calls.append(limit)
        if limit is None:
            return ("fall", 135, 0)
        return ('{"decision":"uncertain", "reason":"occlusion"}', 130, 12)

    monkeypatch.setattr(provider, "_generate", generate)
    req = request_for_camera(tmp_path / "frame.jpg")
    assert camera.review(req).decision == "fall"
    assert router.review(req).decision == "uncertain"
    assert calls == [None, 512]
    assert not router.lock.locked()


@pytest.mark.parametrize(
    "values,answer",
    [
        ([1.0, 3.0, 2.0], "not_fall"),
        ([3.0, 3.0, 2.0], ""),
        ([1.0, float("nan"), 2.0], ""),
        ([1.0, -1.0, 2.0], "uncertain"),
        ([2.0, 1.0, -1.0], "fall"),
    ],
)
def test_read_one_label_position(values, answer):
    torch = pytest.importorskip("torch")
    data = {
        "input_ids": torch.tensor([[7, 4, 2]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
    }

    def forward(**kw):
        assert kw["logits_to_keep"] == 1 and kw["use_cache"] is False
        assert kw["attention_mask"].min().item() == 1
        assert kw["mm_token_type_ids"][0, 3:].sum().item() == 0
        assert not torch.is_grad_enabled()
        logits = torch.zeros(1, 1, 128)
        logits[0, 0, list(b"fnu")] = torch.tensor(values)
        return SimpleNamespace(logits=logits)

    label, n_in, n_out = classify_camera(forward, Tokens(), data)
    assert label == answer and n_out == 0 and n_in == 3 + len('{"decision": "')
    assert data["input_ids"].shape[1] == 3
