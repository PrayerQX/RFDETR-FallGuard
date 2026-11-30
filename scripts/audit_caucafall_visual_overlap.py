"""Screen new AVI frames against training images and previously used GMDCSA videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data/processed/fallen-person/dataset"
GMDC_ROOT = (
    ROOT
    / "data/raw/gmdcsa24/extracted"
    / "ekramalam-GMDCSA24-A-Dataset-for-Human-Fall-Detection-in-Videos-d3edb5d"
)
GMDC_MANIFEST = ROOT / "data/processed/gmdcsa24/manifest.json"
CAUTION_DISTANCE = 8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def phash(image: np.ndarray) -> np.uint64:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(small.astype(np.float32))[:8, :8].reshape(-1)
    bits = np.packbits((dct >= np.median(dct[1:])).astype(np.uint8)).tobytes()
    return np.uint64(int.from_bytes(bits, "big"))


def reference_hashes() -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    hashes: list[np.uint64] = []
    labels: list[dict[str, Any]] = []
    annotations = {}
    for split in ("train", "valid", "test"):
        directory = TRAIN / split
        annotation = directory / "_annotations.coco.json"
        source = json.loads(annotation.read_text(encoding="utf-8"))
        annotations[split] = sha256(annotation)
        for item in source["images"]:
            path = directory / item["file_name"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode training image: {path}")
            hashes.append(phash(image))
            labels.append({"source": "fallen-person", "split": split, "path": str(path)})

    gmdc = json.loads(GMDC_MANIFEST.read_text(encoding="utf-8"))
    for record in gmdc["records"]:
        path = (GMDC_ROOT / record["relative_path"]).resolve()
        if not path.is_relative_to(GMDC_ROOT.resolve()) or sha256(path) != record["sha256"]:
            raise ValueError(f"GMDCSA source video hash mismatch: {record['video_id']}")
        reader = cv2.VideoCapture(str(path))
        if not reader.isOpened():
            raise ValueError(f"Could not open GMDCSA source video: {path}")
        frame_index = 0
        sampled = 0
        try:
            while True:
                okay, frame = reader.read()
                if not okay:
                    break
                if frame_index % 10 == 0:
                    hashes.append(phash(frame))
                    labels.append(
                        {
                            "source": "gmdcsa24",
                            "video_id": record["video_id"],
                            "frame": frame_index,
                        }
                    )
                    sampled += 1
                frame_index += 1
        finally:
            reader.release()
        if not sampled:
            raise ValueError(f"No GMDCSA frames decoded: {record['video_id']}")
    return np.array(hashes, dtype=np.uint64), labels, annotations


def nearest(hash_value: np.uint64, references: np.ndarray, lut: np.ndarray) -> tuple[int, int]:
    xor = np.bitwise_xor(references, hash_value)
    distance = np.zeros(len(references), dtype=np.uint8)
    for shift in (0, 16, 32, 48):
        chunk = ((xor >> np.uint64(shift)) & np.uint64(0xFFFF)).astype(np.uint16)
        distance += lut[chunk]
    index = int(np.argmin(distance))
    return int(distance[index]), index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--videos-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if manifest.get("kind") != "CAUCAFALL_V4_PUBLIC_AVI_METADATA" or len(manifest["videos"]) != 100:
        raise ValueError("Expected frozen 100-video CAUCAFall v4 manifest")
    refs, labels, annotation_hashes = reference_hashes()
    lut = np.array([value.bit_count() for value in range(65536)], dtype=np.uint8)
    rows = []
    flagged_pairs = []
    for index, item in enumerate(manifest["videos"], start=1):
        path = (args.videos_root / item["subject"] / item["activity"] / item["filename"]).resolve()
        if not path.is_relative_to(args.videos_root.resolve()) or sha256(path) != item["sha256"]:
            raise ValueError(f"Publisher video SHA-256 mismatch: {item['file_id']}")
        reader = cv2.VideoCapture(str(path))
        if not reader.isOpened():
            raise ValueError(f"Could not open external AVI: {path}")
        frame_index = 0
        closest: dict[str, Any] | None = None
        try:
            while True:
                okay, frame = reader.read()
                if not okay:
                    break
                distance, ref_index = nearest(phash(frame), refs, lut)
                if closest is None or distance < closest["distance"]:
                    closest = {
                        "distance": distance,
                        "external_frame": frame_index,
                        "reference": labels[ref_index],
                    }
                if distance <= CAUTION_DISTANCE:
                    flagged_pairs.append(
                        {
                            "file_id": item["file_id"],
                            "external_frame": frame_index,
                            "distance": distance,
                            "reference": labels[ref_index],
                        }
                    )
                frame_index += 1
        finally:
            reader.release()
        if frame_index == 0 or closest is None:
            raise ValueError(f"External AVI decoded zero frames: {item['file_id']}")
        rows.append({"file_id": item["file_id"], "frames": frame_index, "closest": closest})
        print(
            f"{index}/100 {item['filename']}: {frame_index} frames, min={closest['distance']}",
            flush=True,
        )
    result = {
        "kind": "CAUCAFALL_V4_VISUAL_OVERLAP_SCREENING",
        "status": "requires_human_overlap_review" if flagged_pairs else "screening_passed",
        "method": (
            "64-bit DCT perceptual hash; every external frame vs all 2876 training images "
            "and every tenth GMDCSA frame"
        ),
        "caution_hamming_distance_max": CAUTION_DISTANCE,
        "limitation": (
            "A passed perceptual-hash screen reduces visible near-duplicate risk; it cannot "
            "prove provenance or detect every crop and transformation."
        ),
        "manifest_sha256": sha256(args.manifest),
        "gmdcsa_manifest_sha256": sha256(GMDC_MANIFEST),
        "training_annotation_sha256": annotation_hashes,
        "reference_images_and_frames": len(refs),
        "external_videos": len(rows),
        "external_frames": sum(row["frames"] for row in rows),
        "flagged_pairs": flagged_pairs,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(result["status"], len(flagged_pairs))


if __name__ == "__main__":
    main()
