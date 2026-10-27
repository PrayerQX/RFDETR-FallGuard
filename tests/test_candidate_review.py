from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from fallguard.schemas import ImageRef
from fallguard.video import write_image
from scripts.build_candidate_review import build_review_data


@pytest.fixture
def review_inputs(tmp_path):
    image = tmp_path / "person.jpg"
    digest = write_image(image, np.zeros((8, 8, 3), dtype=np.uint8))
    reference = ImageRef(path=image, sha256=digest, width=8, height=8, kind="person_crop")
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"source path fixture; no video decode")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "video_id": "clip",
                        "subject_id": 1,
                        "relative_path": "clip.mp4",
                        "sha256": hashlib.sha256(video.read_bytes()).hexdigest(),
                    }
                ]
            }
        )
    )
    candidate = {
        "video_id": "clip",
        "candidate_id": "clip#1",
        "event_start_seconds": 1,
        "images": {
            "during": {
                "frame_id": 1,
                "timestamp_seconds": 1,
                "person_crop": reference.model_dump(mode="json"),
            }
        },
    }
    bundle_path = tmp_path / "bundle.json"
    bundle = {
        "status": "passed",
        "formal_ground_truth": False,
        "source_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "effective_config": {"detector": {"model_variant": "small"}},
        "videos": [{"video_id": "clip"}],
        "candidates": [candidate],
    }
    bundle_path.write_text(json.dumps(bundle))
    return tmp_path, bundle_path, manifest, bundle


@pytest.mark.unit
def test_review_page_supports_single_view_without_creating_a_human_decision(review_inputs):
    root, bundle, manifest, _ = review_inputs
    result = build_review_data(bundle, manifest, root, None)
    assert list(result["candidates"][0]["image_urls"]) == ["during"]
    assert result["candidates"][0]["ai_visual_decision"] is None
    assert result["videos"][0]["review_status"] == "pending"
    assert result["videos"][0]["video_decision"] is None
    assert result["source_video_reviews_sha256"] is None


@pytest.mark.unit
def test_review_page_rejects_a_changed_source_video(review_inputs):
    root, bundle, manifest, _ = review_inputs
    (root / "clip.mp4").write_bytes(b"different video")
    with pytest.raises(ValueError, match="video hash"):
        build_review_data(bundle, manifest, root, None)


@pytest.mark.unit
def test_review_page_rejects_locked_subjects(review_inputs):
    root, bundle_path, manifest, bundle = review_inputs
    manifest.write_text(json.dumps({"records": [{"video_id": "clip", "subject_id": 4}]}))
    bundle["source_manifest_sha256"] = hashlib.sha256(manifest.read_bytes()).hexdigest()
    bundle_path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="S1-S3"):
        build_review_data(bundle_path, manifest, root, None)


@pytest.mark.unit
@pytest.mark.parametrize("mismatch", ["bundle", "images", "ids", "status"])
def test_review_page_rejects_mismatched_model_evidence(review_inputs, mismatch):
    root, bundle_path, manifest, bundle = review_inputs
    report = {
        "status": "passed",
        "manifest_sha256": {"small": hashlib.sha256(bundle_path.read_bytes()).hexdigest()},
        "rows": [
            {
                "candidate_id": "clip#1",
                "status": "passed",
                "decision": "uncertain",
                "image_sha256": [
                    bundle["candidates"][0]["images"]["during"]["person_crop"]["sha256"]
                ],
            }
        ],
    }
    if mismatch == "bundle":
        report["manifest_sha256"]["small"] = "0" * 64
    elif mismatch == "images":
        report["rows"][0]["image_sha256"] = ["0" * 64]
    elif mismatch == "ids":
        report["rows"][0]["candidate_id"] = "other"
    else:
        report["rows"][0]["status"] = "failed"
    path = root / "qwen.json"
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        build_review_data(bundle_path, manifest, root, path)
