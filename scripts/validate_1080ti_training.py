#!/usr/bin/env python3
"""Offline Small training smoke test; generated weights are not production replacements."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any

from validate_1080ti import GPUSampler, memory, sha256, write_json


def prepare_subset(source: Path, target: Path) -> dict[str, Any]:
    from fallguard.data_audit import _audit_split, validate_training_audit

    names = {0: "fallen", 1: "lying", 2: "sitting", 3: "standing"}
    rng = random.Random(1080)
    used_hashes = set()
    report: dict[str, Any] = {
        "dataset_root": str(target.resolve()),
        "source_dataset": str(source.resolve()),
        "purpose": "runtime_smoke_only_not_formal_accuracy",
        "rfdetr_contiguous_class_names": names,
        "splits": {},
        "records": [],
        "source_annotation_sha256": {},
    }
    for split, per_class in (("train", 8), ("valid", 4)):
        original = source / split / "_annotations.coco.json"
        report["source_annotation_sha256"][split] = sha256(original)
        coco = json.loads(original.read_text(encoding="utf-8"))
        assert {x["id"]: x["name"] for x in coco["categories"]} == names
        images = {x["id"]: x for x in coco["images"]}
        selected = set()
        for category in names:
            ids = sorted(
                {a["image_id"] for a in coco["annotations"] if a["category_id"] == category}
            )
            rng.shuffle(ids)
            count = 0
            for image_id in ids:
                if image_id in selected:
                    continue
                path = (source / split / images[image_id]["file_name"]).resolve()
                assert path.is_relative_to((source / split).resolve())
                digest = sha256(path)
                if digest in used_hashes:
                    continue
                selected.add(image_id)
                used_hashes.add(digest)
                destination = target / split / images[image_id]["file_name"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)
                count += 1
                if count == per_class:
                    break
            assert count == per_class
        subset = dict(coco)
        subset["images"] = [images[i] for i in sorted(selected)]
        subset["annotations"] = [a for a in coco["annotations"] if a["image_id"] in selected]
        write_json(target / split / "_annotations.coco.json", subset)
        logical = "train" if split == "train" else "validation"
        summary, _, records = _audit_split(target, logical, split)
        report["splits"][logical] = summary
        report["records"].extend(records)
    report["structure_and_labels_valid"] = True
    report["training_ready"] = True
    report["formal_original_split_evaluation_eligible"] = False
    report["cross_split_exact_duplicates"] = 0
    report["near_duplicate_and_group_isolation_not_established"] = True
    audit = target.parent / "subset-audit.json"
    write_json(audit, report)
    validate_training_audit(audit, target, names)
    return report


def run(args: argparse.Namespace, report: dict[str, Any]) -> None:
    import numpy as np
    import torch
    from pytorch_lightning import seed_everything

    if TYPE_CHECKING:

        class Callback:
            pass
    else:
        from pytorch_lightning import Callback

    from rfdetr.config import RFDETRSmallConfig, TrainConfig
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer

    torch.set_num_threads(4)
    seed_everything(1080, workers=True)
    report["torch"] = torch.__version__
    report["gpu"] = torch.cuda.get_device_name()
    report["initial_checkpoint_sha256"] = sha256(args.weights)
    report["subset"] = prepare_subset(args.dataset, args.output / "dataset")
    config = RFDETRSmallConfig(
        num_classes=4,
        pretrain_weights=str(args.weights.resolve()),
        amp=False,
        device="cuda",
        model_name="RFDETRSmall",
    )
    tc = TrainConfig(
        dataset_dir=str((args.output / "dataset").resolve()),
        output_dir=str((args.output / "training").resolve()),
        dataset_file="roboflow",
        epochs=2,
        batch_size=1,
        grad_accum_steps=4,
        lr=1e-5,
        lr_encoder=1e-5,
        num_workers=0,
        accelerator="gpu",
        devices=1,
        multi_scale=False,
        scale_jitter=False,
        square_resize_div_64=True,
        use_ema=False,
        tensorboard=False,
        wandb=False,
        run_test=False,
        checkpoint_interval=1,
        seed=1080,
        compute_val_loss=True,
        train_log_on_step=True,
        class_names=["fallen", "lying", "sitting", "standing"],
        notes={"purpose": "1080ti_short_training_only", "formal_accuracy": False},
    )
    write_json(args.output / "model-config.json", config.model_dump(mode="json"))
    write_json(args.output / "train-config.json", tc.model_dump(mode="json"))
    report["config"] = {
        "epochs": 2,
        "batch_size": 1,
        "grad_accum_steps": 4,
        "precision": "32-true",
        "resolution": config.resolution,
        "use_ema": False,
        "learning_rate": 1e-5,
    }
    report["train_batches"] = []
    report["optimizer_checks"] = []
    report["validation_epochs"] = []

    class Recorder(Callback):
        def on_train_batch_start(
            self, trainer: Any, pl_module: Any, batch: Any, batch_idx: int
        ) -> None:
            torch.cuda.synchronize()
            self.started = time.perf_counter()

        def on_train_batch_end(
            self, trainer: Any, pl_module: Any, outputs: Any, batch: Any, batch_idx: int
        ) -> None:
            torch.cuda.synchronize()
            loss = float(trainer.callback_metrics["train/loss_step"].item())
            assert math.isfinite(loss) and loss >= 0
            report["train_batches"].append(
                {
                    "epoch": trainer.current_epoch,
                    "batch": batch_idx,
                    "loss": loss,
                    "seconds": time.perf_counter() - self.started,
                }
            )
            if (batch_idx + 1) % 8 == 0:
                print(
                    f"epoch={trainer.current_epoch + 1} batch={batch_idx + 1}/32 loss={loss:.6f}",
                    flush=True,
                )
            write_json(args.output / "progress.json", report)

        def on_before_optimizer_step(self, trainer: Any, pl_module: Any, optimizer: Any) -> None:
            norms = torch.stack(
                [
                    p.grad.detach().float().norm()
                    for p in pl_module.parameters()
                    if p.grad is not None
                ]
            )
            assert bool(torch.isfinite(norms).all())
            total = float(norms.norm())
            report["optimizer_checks"].append({"step": trainer.global_step, "gradient_l2": total})
            assert total > 0

        def on_validation_epoch_start(self, trainer: Any, pl_module: Any) -> None:
            torch.cuda.synchronize()
            self.val_start = time.perf_counter()

        def on_validation_end(self, trainer: Any, pl_module: Any) -> None:
            torch.cuda.synchronize()
            metrics = {
                k: float(v.item())
                for k, v in trainer.callback_metrics.items()
                if k.startswith("val/") and v.numel() == 1
            }
            assert "val/loss" in metrics and math.isfinite(metrics["val/loss"])
            report["validation_epochs"].append(
                {
                    "epoch": trainer.current_epoch,
                    "seconds": time.perf_counter() - self.val_start,
                    "metrics": metrics,
                }
            )
            print(
                f"validation epoch={trainer.current_epoch + 1}: loss={metrics['val/loss']:.6f}",
                flush=True,
            )

    start = time.perf_counter()
    module = RFDETRModelModule(config, tc)
    initial_head = module.model.class_embed.weight.detach().cpu().clone()
    data = RFDETRDataModule(config, tc)
    trainer = build_trainer(
        tc, config, num_sanity_val_steps=0, log_every_n_steps=1, enable_model_summary=False
    )
    callbacks = getattr(trainer, "callbacks", None)
    if not isinstance(callbacks, list):
        raise TypeError("Expected a Lightning trainer with a list of callbacks")
    callbacks.insert(0, Recorder())
    report["setup_seconds"] = time.perf_counter() - start
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.fit(module, datamodule=data)
    torch.cuda.synchronize()
    report["fit_seconds_including_validation_and_checkpoints"] = time.perf_counter() - start
    report["fit_memory"] = memory(torch)
    report["optimizer_steps"] = trainer.global_step
    report["weight_update_max_abs"] = float(
        (module.model.class_embed.weight.detach().cpu() - initial_head).abs().max()
    )
    assert report["weight_update_max_abs"] > 0
    assert len(report["train_batches"]) == 64 and trainer.global_step == 16
    assert len(report["validation_epochs"]) == 2
    report["epoch_mean_train_loss"] = [
        float(np.mean([r["loss"] for r in report["train_batches"] if r["epoch"] == e]))
        for e in range(2)
    ]
    report["train_batches_per_epoch"] = dict(Counter(r["epoch"] for r in report["train_batches"]))
    checkpoint = args.output / "training" / "smoke-final.ckpt"
    start = time.perf_counter()
    trainer.save_checkpoint(checkpoint)
    report["explicit_checkpoint_save_seconds"] = time.perf_counter() - start
    verify_saved(args, report, config, tc, module.state_dict())


def verify_saved(
    args: argparse.Namespace,
    report: dict[str, Any],
    config: Any,
    tc: Any,
    original_state: dict[str, Any],
) -> None:
    import numpy as np
    import torch
    from PIL import Image
    from rfdetr import RFDETRSmall
    from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer
    from supervision import Detections

    torch.set_num_threads(4)
    data = RFDETRDataModule(config, tc)
    checkpoint = args.output / "training" / "smoke-final.ckpt"
    stored = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert stored["global_step"] == 16 and stored["optimizer_states"]
    report["checkpoint_contains_optimizer_state"] = True
    start = time.perf_counter()
    loaded = RFDETRModelModule.load_from_checkpoint(
        checkpoint,
        model_config=config.model_copy(update={"pretrain_weights": None}),
        train_config=tc,
        strict=False,
        map_location="cpu",
        weights_only=False,
    )
    report["reload_seconds"] = time.perf_counter() - start
    reloaded_state = loaded.state_dict()
    # RF-DETR fixes strict_loading=False; explicitly compare every key and tensor
    # to retain a stronger completeness check than the permissive loader alone.
    assert original_state.keys() == reloaded_state.keys()
    for key in original_state:
        assert torch.equal(original_state[key].cpu(), reloaded_state[key].cpu()), key
    report["reload_all_state_tensors_exactly_equal"] = True
    report["reload_state_tensor_count"] = len(original_state)
    eval_trainer = build_trainer(
        tc, config, include_training_callbacks=False, enable_model_summary=False
    )
    start = time.perf_counter()
    report["reloaded_validation"] = eval_trainer.validate(loaded, datamodule=data, verbose=False)[0]
    torch.cuda.synchronize()
    report["reloaded_validation_seconds"] = time.perf_counter() - start
    expected = report["validation_epochs"][-1]["metrics"]["val/loss"]
    actual = report["reloaded_validation"]["val/loss"]
    assert abs(expected - actual) < 1e-5, (expected, actual)
    report["reloaded_validation_loss_matches"] = True
    best = args.output / "training" / "checkpoint_best_total.pth"
    assert best.is_file()
    start = time.perf_counter()
    inference = RFDETRSmall.from_checkpoint(str(best), num_classes=4, device="cuda")
    valid = json.loads((args.output / "dataset/valid/_annotations.coco.json").read_text())
    image_path = args.output / "dataset/valid" / valid["images"][0]["file_name"]
    with Image.open(image_path) as image:
        detections = inference.predict(image.convert("RGB"), threshold=0.4)
    torch.cuda.synchronize()
    report["best_checkpoint_reload_and_inference_seconds"] = time.perf_counter() - start
    if not isinstance(detections, Detections):
        raise ValueError("checkpoint verification expected single-image bounding-box detections")
    if detections.confidence is None or detections.class_id is None:
        raise ValueError("checkpoint verification requires confidence and class IDs")
    assert np.isfinite(detections.xyxy).all() and np.isfinite(detections.confidence).all()
    assert len(detections) > 0
    write_json(
        args.output / "reloaded-detections.json",
        {
            "image": str(image_path),
            "xyxy": detections.xyxy.tolist(),
            "confidence": detections.confidence.tolist(),
            "class_id": detections.class_id.tolist(),
        },
    )
    report["reloaded_detection_count"] = len(detections)
    report["checkpoints"] = [
        {"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha256(p)}
        for p in sorted((args.output / "training").glob("*"))
        if p.suffix in {".pth", ".ckpt"}
    ]
    assert sha256(args.weights) == report["initial_checkpoint_sha256"]
    for split, digest in report["subset"]["source_annotation_sha256"].items():
        assert sha256(args.dataset / split / "_annotations.coco.json") == digest
    report["source_checkpoint_and_annotations_unchanged"] = True


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root / "artifacts/training-1080ti-20261018")
    parser.add_argument(
        "--dataset", type=Path, default=root / "data/processed/fallen-person/dataset"
    )
    parser.add_argument(
        "--weights", type=Path, default=root / "checkpoints/small/checkpoint_best_total.pth"
    )
    parser.add_argument(
        "--verify-report",
        type=Path,
        help="Continue checkpoint verification from an archived training report",
    )
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (args.output / "report.json").exists():
        parser.error(
            "output already contains a report; choose a new directory to preserve evidence"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    report: dict[str, Any] = {
        "purpose": "short_training_runtime_validation",
        "formal_accuracy": False,
    }
    sampler = GPUSampler()
    sampler.thread.start()
    start = time.perf_counter()
    try:
        if args.verify_report:
            import torch
            from rfdetr.config import RFDETRSmallConfig, TrainConfig

            report.update(json.loads(args.verify_report.read_text(encoding="utf-8")))
            report.pop("error", None)
            report.pop("traceback", None)
            report["prior_attempt_wall_seconds"] = report.pop("total_wall_seconds")
            report["training_device_sampled_peak_used_mib"] = report["device_sampled_peak_used_mib"]
            report["verification_continued_from"] = str(args.verify_report.resolve())
            config = RFDETRSmallConfig.model_validate_json(
                (args.output / "model-config.json").read_text()
            )
            tc = TrainConfig.model_validate_json((args.output / "train-config.json").read_text())
            reference = torch.load(
                args.output / "training/checkpoint_1.ckpt", map_location="cpu", weights_only=False
            )["state_dict"]
            verify_saved(args, report, config, tc, reference)
        else:
            run(args, report)
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        traceback.print_exc()
    finally:
        report["total_wall_seconds"] = time.perf_counter() - start
        sampler.stop.set()
        sampler.thread.join(timeout=6)
        report["device_sampled_peak_used_mib"] = max(
            (r["device_used_mib"] for r in sampler.rows), default=None
        )
        report["all_attempts_device_peak_used_mib"] = max(
            report.get("training_device_sampled_peak_used_mib", 0),
            report["device_sampled_peak_used_mib"] or 0,
        )
        write_json(
            args.output / "gpu-samples.json", {"samples": sampler.rows, "errors": sampler.errors}
        )
        write_json(args.output / "report.json", report)
        print(
            json.dumps(
                {
                    k: v
                    for k, v in report.items()
                    if k not in {"subset", "train_batches", "traceback"}
                },
                indent=2,
            ),
            flush=True,
        )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
