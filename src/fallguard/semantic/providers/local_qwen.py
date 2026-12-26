"""Local Qwen-compatible vision-language provider with diagnostic failure states."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, cast

from fallguard.device import inspect_device
from fallguard.exceptions import (
    DependencyUnavailableError,
    ModelUnavailableError,
    ProviderUnavailableError,
)
from fallguard.schemas import ProviderCapabilities, SemanticAssessment, SemanticReviewRequest
from fallguard.semantic.base import ProviderPayload, SemanticProvider


def parse_provider_payload(decoded: str) -> ProviderPayload:
    """Accept raw JSON or one conventional JSON code fence, then validate strictly."""

    stripped = decoded.strip()
    if "```" in stripped and not stripped.startswith("```"):
        raise ValueError("extra text appears outside Markdown fences")
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) < 3 or lines[0].lower() not in {"```", "```json"} or lines[-1] != "```":
            raise ValueError("invalid or multiple Markdown fences around JSON payload")
        stripped = "\n".join(lines[1:-1]).strip()
    return ProviderPayload.model_validate_json(stripped)


class LocalQwenProvider(SemanticProvider):
    name = "local_qwen"
    is_cloud = False
    capabilities = ProviderCapabilities(
        supports_images=True,
        supports_structured_output=False,
        max_images=8,
        input_mode="images_and_text",
    )

    def __init__(self, model_path: str | Path, *, model_name: str | None = None) -> None:
        self.model_path = Path(model_path)
        self.model = model_name or self.model_path.name
        self._processor: Any | None = None
        self._model: Any | None = None
        self._camera_warmed = False

    def health_check(self, *, live: bool = False) -> dict[str, str | bool]:
        try:
            import transformers  # noqa: F401
        except ImportError:
            return {"available": False, "live_call": False, "detail": "transformers missing"}
        return {
            "available": self.model_path.exists(),
            "live_call": False,
            "detail": "local path/dependency check only; model is not loaded",
        }

    def load(self) -> None:
        if self._model is not None:
            return
        if not self.model_path.exists():
            raise ModelUnavailableError(f"local Qwen model path does not exist: {self.model_path}")
        try:
            import torch
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise DependencyUnavailableError("install .[local-vlm] for Local Qwen") from exc
        try:
            device = inspect_device()
            if device.cuda_available and device.cuda_arch_compatible is False:
                raise ModelUnavailableError(device.diagnostic)
            self._processor = cast(Any, AutoProcessor).from_pretrained(
                self.model_path,
                local_files_only=True,
                trust_remote_code=False,
            )
            load_options: dict[str, Any] = {
                "device_map": "auto",
                "local_files_only": True,
                "trust_remote_code": False,
            }
            if torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] <= 6:
                # Pascal cannot run the newer flash-attention paths; FP32 also exceeds 11 GiB.
                load_options.update(
                    dtype=torch.float16,
                    device_map={"": 0},
                    attn_implementation="eager",
                )
            self._model = AutoModelForMultimodalLM.from_pretrained(self.model_path, **load_options)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ModelUnavailableError(f"failed to load Local Qwen: {exc}") from exc

    def _prepare(self, content: list[dict[str, object]]) -> Any:
        self.load()
        if self._processor is None or self._model is None:
            raise ModelUnavailableError("Local Qwen load returned no processor or model")
        processor: Any = self._processor
        model: Any = self._model
        messages: list[dict[str, object]] = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        if hasattr(model, "device") and hasattr(inputs, "to"):
            inputs = inputs.to(model.device)
        elif hasattr(model, "device"):
            inputs = {key: value.to(model.device) for key, value in inputs.items()}
        return inputs

    def warm_camera(self) -> None:
        """Prime model kernels once per load, without camera data or recorded events."""
        if self._camera_warmed:
            return
        try:
            from PIL import Image

            inputs = self._prepare(
                [
                    {"type": "image", "image": Image.new("RGB", (320, 180))},
                    {"type": "text", "text": "Initialize the camera classifier."},
                ]
            )
            processor: Any = self._processor
            classify_camera(self._model, processor.tokenizer, inputs)
        except (ValueError, TypeError, KeyError, AttributeError, RuntimeError, OSError) as exc:
            raise ProviderUnavailableError("Local camera warm-up failed") from exc
        self._camera_warmed = True

    def _generate(
        self, request: SemanticReviewRequest, prompt: str, limit: int | None
    ) -> tuple[str, int, int]:
        content: list[dict[str, object]] = [
            {"type": "image", "path": str(item.path.resolve())} for item in request.image_refs
        ]
        content.append({"type": "text", "text": prompt})
        inputs = self._prepare(content)
        processor: Any = self._processor
        model: Any = self._model
        prompt_length = int(inputs["input_ids"].shape[1])
        if limit is None:
            return classify_camera(model, processor.tokenizer, inputs)
        generated = model.generate(**inputs, max_new_tokens=limit, do_sample=False)
        decoded = processor.batch_decode(
            generated[:, prompt_length:],
            skip_special_tokens=True,
        )[0]
        return decoded, int(prompt_length), int(generated.shape[1] - prompt_length)

    def review(self, request: SemanticReviewRequest) -> SemanticAssessment:
        return self._assess(request, compact=False)

    def review_camera(self, request: SemanticReviewRequest) -> SemanticAssessment:
        """Classify the first label position without generating a free-text explanation."""
        return self._assess(request, compact=True)

    def _assess(self, request: SemanticReviewRequest, *, compact: bool) -> SemanticAssessment:
        self.load()
        schema_instruction = (
            "Return exactly one JSON object and no markdown or extra text. Use these exact "
            "fields and JSON types: decision is one of fall, not_fall, uncertain; confidence "
            "is a number from 0 to 1 or null; reason is a non-empty string; "
            "attempt_to_stand is true, false, or null; risk_level is one of low, medium, "
            "high, unknown; model_recommends_alert is true, false, or null."
        )
        started = time.perf_counter()
        retry = None
        try:
            if compact and request.image_refs:
                raw, nin, nout = self._generate(
                    request, schema_instruction + "\n" + request.text_context, None
                )
                payload = camera_payload(raw, len(request.image_refs))
            else:
                payload = None
                nin = nout = 0
            if payload is None:
                if compact:
                    retry = "No valid camera label; repeated full structured review"
                decoded, inputs, outputs = self._generate(
                    request, schema_instruction + "\n" + request.text_context, 512
                )
                nin += inputs
                nout += outputs
                payload = parse_provider_payload(decoded)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise ProviderUnavailableError(
                "Local Qwen review failed or returned invalid output: "
                f"{exc}; decoded_prefix={locals().get('decoded', '')[:1000]!r}"
            ) from exc
        return SemanticAssessment(
            **payload.model_dump(),
            provider=self.name,
            model=self.model,
            input_mode="images_and_text" if request.image_refs else "text",
            latency_ms=(time.perf_counter() - started) * 1000.0,
            input_tokens=nin,
            output_tokens=nout,
            fallback_reason=retry,
            schema_valid=True,
            provider_success=True,
        )

    def close(self) -> None:
        self._model = None
        self._processor = None
        self._camera_warmed = False


LABELS = ("fall", "not_fall", "uncertain")


def camera_tokens(tokenizer: Any) -> tuple[list[int], list[int]] | None:
    """Verify that the first token uniquely identifies each class in this tokenizer."""
    prefix = '{"decision": "'
    shared = list(tokenizer.encode(prefix, add_special_tokens=False))
    options = []
    for label in LABELS:
        text = json.dumps({"decision": label})
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        if len(ids) <= len(shared) or ids[: len(shared)] != shared or tokenizer.decode(ids) != text:
            return None
        options.append(ids[len(shared)])
    return (shared, options) if shared and len(set(options)) == len(LABELS) else None


def classify_camera(model: Any, tokenizer: Any, inputs: Any) -> tuple[str, int, int]:
    """Use the three label logits once. These are not calibrated probabilities."""
    import torch

    mapping = camera_tokens(tokenizer)
    if mapping is None:
        return "", 0, 0
    shared, options = mapping
    data = dict(inputs)
    ids = data["input_ids"]
    if ids.shape[0] != 1:
        return "", 0, 0
    for name, fill in (("attention_mask", 1), ("mm_token_type_ids", 0), ("token_type_ids", 0)):
        if name in data:
            values = data[name]
            if values.shape != ids.shape:
                return "", 0, 0
            extra = values.new_full((1, len(shared)), fill)
            data[name] = torch.cat((values, extra), dim=1)
    data["input_ids"] = torch.cat((ids, ids.new_tensor([shared])), dim=1)
    size = int(data["input_ids"].shape[1])
    try:
        with torch.inference_mode():
            out = model(**data, use_cache=False, logits_to_keep=1)
            scores = out.logits[0, -1, options].float().tolist()
    except (TypeError, IndexError, AttributeError, NotImplementedError):
        # A local provider without this forward signature can still use structured decoding.
        return "", size, 0
    if not all(math.isfinite(v) for v in scores) or scores.count(max(scores)) != 1:
        return "", size, 0
    return LABELS[scores.index(max(scores))], size, 0


def camera_payload(raw: str, views: int) -> ProviderPayload | None:
    if raw not in LABELS or views < 1:
        return None
    return ProviderPayload.model_validate(
        {
            "decision": raw,
            "reason": f"Camera classification with {views} views: {raw}.",
        }
    )
