"""Camera-only review settings, independent of the archived video protocol."""

from __future__ import annotations

import os
from dataclasses import dataclass

from fallguard.config import AppConfig
from fallguard.schemas import SemanticAssessment, SemanticReviewRequest
from fallguard.semantic.base import SemanticProvider
from fallguard.semantic.providers.local_qwen import LocalQwenProvider


@dataclass(frozen=True)
class CameraProfile:
    name: str
    compact: bool
    core_after_s: float
    scene_after_s: float

    def configure(self, config: AppConfig) -> None:
        if self.compact:
            config.event.after_offset_seconds = self.core_after_s


STANDARD = CameraProfile("standard", False, 1.0, 1.5)
FAST = CameraProfile("fast", True, 0.35, 0.35)


def camera_profile() -> CameraProfile:
    value = os.getenv("FALLGUARD_CAMERA_PROFILE", FAST.name).strip().lower()
    if value == STANDARD.name:
        return STANDARD
    if value == FAST.name:
        return FAST
    raise ValueError("FALLGUARD_CAMERA_PROFILE must be standard or fast")


class CameraProvider(SemanticProvider):
    """Borrow the model inside the hub's shared inference lock."""

    name = LocalQwenProvider.name
    capabilities = LocalQwenProvider.capabilities

    def __init__(self, owner: LocalQwenProvider):
        self.owner = owner
        self.model = owner.model

    def health_check(self, *, live: bool = False) -> dict[str, str | bool]:
        return self.owner.health_check(live=live)

    def review(self, request: SemanticReviewRequest) -> SemanticAssessment:
        return self.owner.review_camera(request)
