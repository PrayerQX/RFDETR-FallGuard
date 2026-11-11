#!/usr/bin/env python3
"""Test a five-view temporal-context prompt on selected development candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from pathlib import Path

from validate_1080ti import GPUSampler, write_json

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt", choices=("original", "evidence", "conservative"), default="original"
    )
    parser.add_argument(
        "--incomplete-context",
        action="store_true",
        help="Explore two person frames with surrounding scene frames",
    )
    parser.add_argument(
        "--targeted-development",
        action="store_true",
        help="Allow explicitly label-selected exploratory cases",
    )
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Choose an empty output directory")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import torch

    from fallguard.schemas import FallEvent, ImageRef, SemanticReviewRequest
    from fallguard.semantic.providers.local_qwen import LocalQwenProvider

    torch.set_num_threads(4)
    bundle = json.loads(args.input.read_text(encoding="utf-8"))
    if bundle["status"] != "passed" or (
        bundle["selection_uses_labels"] is not False and not args.targeted_development
    ):
        raise ValueError("Invalid probe input")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    report = {
        "status": "running",
        "formal_ground_truth": False,
        "selection_uses_labels": bool(bundle["selection_uses_labels"]),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "prompt_variant": args.prompt,
        "rows": [],
    }
    sampler = GPUSampler()
    sampler.thread.start()
    started = time.perf_counter()
    provider = LocalQwenProvider(ROOT / "weights/vlm/Qwen3.5-4B", model_name="Qwen3.5-4B")
    try:
        provider.load()
        for c in bundle["candidates"]:
            refs = []
            for item in c["images"]:
                ref = ImageRef.model_validate(item["ref"])
                if hashlib.sha256(ref.path.read_bytes()).hexdigest() != ref.sha256:
                    raise ValueError("Image hash mismatch")
                refs.append(ref)
            expected_count = 4 if args.incomplete_context else 5
            if len(refs) != expected_count:
                raise ValueError(f"Expected {expected_count} chronological views")
            times = [x["timestamp_seconds"] for x in c["images"]]
            event = FallEvent(
                source_id=c["video_id"],
                session_id="five-view-probe",
                track_id=c["track_id"],
                start_frame=c["images"][1]["frame_id"],
                start_time=times[1],
            )
            task = (
                "Determine whether the person has an accidental fall. The five images "
                "are chronological: first and last show the surrounding scene, while "
                "the three middle images show a person-centered view. Consider deliberate "
                "exercise, push-ups, kneeling, standing up, and voluntary lying down. "
                "A change of pose alone does not prove loss of balance. If the evidence "
                "is insufficient, return uncertain."
            )
            if args.prompt == "evidence":
                task = (
                    "Assess whether the person undergoes an accidental fall across five "
                    "chronological images. First and last show the scene; middle images "
                    "are closer views. Look for evidence of an abrupt uncontrolled change, "
                    "loss of balance or dropped objects, and also for continued self-support "
                    "or repeated deliberate exercise. Do not assume a person is resting "
                    "or fell based only on the final posture. Return uncertain when the "
                    "evidence does not distinguish these possibilities."
                )
            if args.prompt == "conservative":
                task = (
                    "Review five chronological images: first and last show the wider scene, "
                    "and the middle three show the person closely. Decide whether an accidental "
                    "fall is visible. A person sitting, kneeling, lying on a floor or bed, "
                    "bending or exercising is not by itself proof of a fall. Consider whether "
                    "there is visible loss of balance or an uncontrolled descent, and whether "
                    "the person maintains voluntary support. Do not invent movement between "
                    "the images; if the available views cannot distinguish a fall from a "
                    "deliberate action, return uncertain."
                )
            if args.incomplete_context:
                task = (
                    "Assess whether the person undergoes an accidental fall across four "
                    "chronological images. First and last show the scene; two middle images "
                    "are closer views. Look for evidence of an abrupt uncontrolled change, "
                    "loss of balance or dropped objects, and also for continued self-support "
                    "or deliberate exercise. Do not assume a person is resting or fell "
                    "based only on the final posture. Return uncertain when the evidence "
                    "does not distinguish these possibilities."
                )
            context = json.dumps(
                {
                    "task": task,
                    "image_timestamps_seconds": times,
                    "semantic_output_language": "English",
                }
            )
            start = time.perf_counter()
            assessment = provider.review(
                SemanticReviewRequest(event=event, text_context=context, image_refs=refs)
            )
            report["rows"].append(
                {
                    "candidate_id": c["candidate_id"],
                    "video_id": c["video_id"],
                    "frames": [x["frame_id"] for x in c["images"]],
                    "assessment": assessment.model_dump(mode="json"),
                    "wall_seconds": time.perf_counter() - start,
                }
            )
            write_json(out / "report.json", report)
            print(c["candidate_id"], assessment.decision, flush=True)
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        provider.close()
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["wall_seconds"] = time.perf_counter() - started
        report["device_sampled_peak_used_mib"] = max(
            (x["device_used_mib"] for x in sampler.rows), default=None
        )
        write_json(out / "report.json", report)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
