"""Consistent semantic inputs for online events and persisted candidate bundles."""

from __future__ import annotations

import hashlib
import json
from itertools import pairwise
from typing import Any

from fallguard.schemas import (
    FallEvent,
    ImageRef,
    KeyframeRole,
    KeyframeSelection,
    SemanticReviewRequest,
)


def event_context(event: FallEvent) -> str:
    views = [item for item in event.keyframes if item.person_crop or item.full_frame]
    roles = [item.role.value for item in views]
    return json.dumps(
        {
            "task": (
                "Determine whether the same person undergoes an accidental fall across "
                "the available chronological views of that person. Distinguish ordinary "
                "sitting, bending, lying down intentionally, and camera artifacts. "
                "If missing views or unclear person identity prevent a reliable judgment, "
                "return uncertain."
            ),
            "image_order": roles,
            "image_timestamps_seconds": [item.timestamp_seconds for item in views],
            "missing_image_roles": [role.value for role in KeyframeRole if role.value not in roles],
            "temporal_candidate_start_seconds": event.start_time,
            "semantic_output_language": "English",
        },
        ensure_ascii=False,
    )


def candidate_request(candidate: dict[str, Any]) -> SemanticReviewRequest:
    """Validate image hashes and chronology without exposing weak labels to the model."""
    selections: dict[KeyframeRole, KeyframeSelection] = {}
    for role in KeyframeRole:
        value = candidate.get("images", {}).get(role.value)
        if not value:
            continue
        references: dict[str, ImageRef] = {}
        for field in ("person_crop", "full_frame"):
            raw = value.get(field)
            if raw is None:
                continue
            reference = ImageRef.model_validate(raw)
            if not reference.retained:
                continue
            payload = reference.path.read_bytes()
            if hashlib.sha256(payload).hexdigest() != reference.sha256:
                raise ValueError(f"keyframe hash mismatch: {reference.path}")
            references[field] = reference
        if not references:
            continue
        selections[role] = KeyframeSelection(
            frame_id=value["frame_id"],
            timestamp_seconds=value["timestamp_seconds"],
            role=role,
            reason=value.get("reason", "persisted candidate view"),
            full_frame=references.get("full_frame"),
            person_crop=references.get("person_crop"),
        )
    # Legacy bundles clamped before/during or during/after to the same video boundary.
    # Omit these duplicate roles instead of pretending that repeated stills show motion.
    during = selections.get(KeyframeRole.DURING)
    if during is not None:
        for role in (KeyframeRole.BEFORE, KeyframeRole.AFTER):
            other = selections.get(role)
            wrong_side = other is not None and (
                (
                    role == KeyframeRole.BEFORE
                    and other.timestamp_seconds >= during.timestamp_seconds
                )
                or (
                    role == KeyframeRole.AFTER
                    and other.timestamp_seconds <= during.timestamp_seconds
                )
            )
            if other is not None and (other.frame_id == during.frame_id or wrong_side):
                if candidate.get("keyframe_person_binding") == "source_session_track":
                    raise ValueError("tracked candidate contains invalid chronological roles")
                del selections[role]
    views = [selections[role] for role in KeyframeRole if role in selections]
    if not views:
        raise ValueError("candidate has no retained keyframe images")
    if any(
        current.timestamp_seconds <= previous.timestamp_seconds
        or current.frame_id <= previous.frame_id
        for previous, current in pairwise(views)
    ):
        raise ValueError("candidate keyframes must be distinct and chronological")
    if candidate.get("event"):
        event = FallEvent.model_validate(candidate["event"])
        if (
            event.source_id != candidate["video_id"]
            or event.track_id != candidate.get("track_id", event.track_id)
            or event.start_time != candidate["event_start_seconds"]
        ):
            raise ValueError("candidate identity does not match its event")
        event.keyframes = views
    else:
        event = FallEvent(
            track_id=candidate.get("track_id", 0),
            source_id=candidate["video_id"],
            session_id="offline-semantic",
            start_frame=views[0].frame_id,
            start_time=candidate["event_start_seconds"],
            keyframes=views,
        )
    return SemanticReviewRequest(
        event=event,
        text_context=event_context(event),
        image_refs=[
            selected_ref
            for item in views
            if (selected_ref := item.person_crop or item.full_frame) is not None
        ],
        cloud_image_consent=False,
    )
