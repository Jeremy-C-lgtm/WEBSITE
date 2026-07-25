"""Run four single-split training strategies and summarize them in one CSV."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders_from_samples
from data.dataset import _discover_clips, _split_samples
from data.preprocessing import resolve_preprocessed_dataset
from evaluation import Evaluator
from models import build_model
from train import resolve_device, validate_training_device
from training import Trainer
from utils.checkpoint import CheckpointManager


FIELDS = [
    "strategy",
    "preprocessing",
    "phase",
    "train_clips",
    "val_clips",
    "test_clips",
    "stage1_clips",
    "best_epoch",
    "best_val_accuracy",
    "best_val_f1_macro",
    "test_accuracy",
    "test_f1_macro",
    "test_pred_count_person_a",
    "test_true_count_person_a",
    "test_pred_count_person_b",
    "test_true_count_person_b",
    "checkpoint",
    "log_dir",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def without_preprocessing(cfg: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(cfg)
    updated.setdefault("data", {}).setdefault("preprocessing", {})["enabled"] = False
    return updated


def stratified_take(samples, fraction: float, seed: int):
    rng = random.Random(seed)
    selected = []
    for label in sorted({label for _, label in samples}):
        class_samples = [sample for sample in samples if sample[1] == label]
        rng.shuffle(class_samples)
        count = max(1, round(len(class_samples) * fraction))
        selected.extend(class_samples[:count])
    rng.shuffle(selected)
    return selected


def prepare_cfg(base_cfg, run_name, strategy, phase, epochs, lr=None, stop_target=None):
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["epochs"] = epochs
    if lr is not None:
        cfg["training"]["learning_rate"] = lr
    if stop_target is None:
        cfg["training"].pop("stop_train_accuracy", None)
        cfg["training"].pop("stop_train_accuracy_patience", None)
    else:
        cfg["training"]["stop_train_accuracy"] = stop_target
        cfg["training"]["stop_train_accuracy_patience"] = 2
    cfg["model"]["freeze_backbone_epochs"] = 2 if phase in {"one_phase", "stage1"} else 0
    root = f"{run_name}/{strategy}/{phase}"
    cfg["paths"]["checkpoint_dir"] = f"checkpoints/{root}"
    cfg["paths"]["log_dir"] = f"logs/{root}"
    return cfg


def train_model(model, train_samples, val_samples, cfg, device, seed):
    train_loader, val_loader, _, class_weights = build_dataloaders_from_samples(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=None,
        cfg=cfg,
        seed=seed,
    )
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        class_weights=class_weights,
        device=device,
    )
    trainer.train()


def evaluate_best(cfg, test_samples, device, seed):
    best_path = Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"
    checkpoint = CheckpointManager.load(str(best_path), device=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, _, test_loader, _ = build_dataloaders_from_samples(
        train_samples=test_samples,
        val_samples=test_samples,
        test_samples=test_samples,
        cfg=cfg,
        seed=seed,
    )
    metrics = Evaluator(cfg, device).evaluate(model, test_loader, split="test")
    return checkpoint, metrics


def row(strategy, preprocessing, phase, train_samples, val_samples, test_samples, stage1_samples, cfg, checkpoint, test):
    metrics = checkpoint.get("metrics", {})
    return {
        "strategy": strategy,
        "preprocessing": preprocessing,
        "phase": phase,
        "train_clips": len(train_samples),
        "val_clips": len(val_samples),
        "test_clips": len(test_samples),
        "stage1_clips": len(stage1_samples) if stage1_samples else "",
        "best_epoch": checkpoint.get("epoch", ""),
        "best_val_accuracy": metrics.get("val_accuracy", ""),
        "best_val_f1_macro": metrics.get("val_f1_macro", ""),
        "test_accuracy": test.get("test_accuracy", ""),
        "test_f1_macro": test.get("test_f1_macro", ""),
        "test_pred_count_person_a": test.get("test_pred_count_person_a", ""),
        "test_true_count_person_a": test.get("test_true_count_person_a", ""),
        "test_pred_count_person_b": test.get("test_pred_count_person_b", ""),
        "test_true_count_person_b": test.get("test_true_count_person_b", ""),
        "checkpoint": str(Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"),
        "log_dir": cfg["paths"]["log_dir"],
    }


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows):
    ranked = sorted(rows, key=lambda item: float(item["test_f1_macro"] or 0.0), reverse=True)
    lines = ["# Four Strategy Training Report", ""]
    for item in ranked:
        lines.append(
            "- {strategy}: test_acc={acc:.4f}, test_f1={f1:.4f}, "
            "best_val_f1={vf1:.4f}, best_epoch={epoch}".format(
                strategy=item["strategy"],
                acc=float(item["test_accuracy"] or 0.0),
                f1=float(item["test_f1_macro"] or 0.0),
                vf1=float(item["best_val_f1_macro"] or 0.0),
                epoch=item["best_epoch"],
            )
        )
    lines.extend(
        [
            "",
            "Use the CSV for exact per-strategy evidence, including prediction counts.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="training data")
    parser.add_argument("--config", default="configs/rocm_curriculum_dark50_420_adamw_lr2e3.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-epochs", type=int, default=18)
    parser.add_argument("--stage2-epochs", type=int, default=24)
    parser.add_argument("--one-phase-epochs", type=int, default=24)
    parser.add_argument("--stage1-fraction", type=float, default=0.20)
    parser.add_argument("--run-name", default="four_strategy_20260708")
    parser.add_argument("--output", default="logs/four_strategy_20260708/results.csv")
    parser.add_argument("--report", default="logs/four_strategy_20260708/report.md")
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config, encoding="utf-8") as handle:
        dark_cfg = yaml.safe_load(handle)
    original_cfg = without_preprocessing(dark_cfg)

    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    strategies = [
        ("one_phase_original", "one_phase", "original", original_cfg),
        ("one_phase_darkened", "one_phase", "darkened", dark_cfg),
        ("two_phase_original", "two_phase", "original", original_cfg),
        ("two_phase_darkened", "two_phase", "darkened", dark_cfg),
    ]
    rows = []
    output = Path(args.output)

    for strategy_name, kind, preprocessing, base_cfg in strategies:
        print(f"\n=== {strategy_name} ===")
        dataset_root = resolve_preprocessed_dataset(args.dataset, base_cfg, device=args.device)
        samples = _discover_clips(Path(dataset_root))
        train_samples, val_samples, test_samples = _split_samples(
            samples,
            base_cfg["data"]["train_split"],
            base_cfg["data"]["val_split"],
            seed=args.seed,
        )
        print(
            f"split: train={len(train_samples)} val={len(val_samples)} "
            f"test={len(test_samples)}"
        )

        if kind == "one_phase":
            cfg = prepare_cfg(
                base_cfg,
                args.run_name,
                strategy_name,
                "one_phase",
                epochs=args.one_phase_epochs,
                lr=base_cfg["training"]["learning_rate"],
            )
            model = build_model(cfg)
            train_model(model, train_samples, val_samples, cfg, device, args.seed)
            checkpoint, test_metrics = evaluate_best(cfg, test_samples, device, args.seed)
            rows.append(
                row(
                    strategy_name,
                    preprocessing,
                    "one_phase",
                    train_samples,
                    val_samples,
                    test_samples,
                    [],
                    cfg,
                    checkpoint,
                    test_metrics,
                )
            )
            write_csv(output, rows)
            continue

        stage1_samples = stratified_take(
            train_samples,
            args.stage1_fraction,
            seed=args.seed,
        )
        model = build_model(base_cfg)
        cfg1 = prepare_cfg(
            base_cfg,
            args.run_name,
            strategy_name,
            "stage1",
            epochs=args.stage1_epochs,
            lr=base_cfg["training"]["learning_rate"],
            stop_target=0.75,
        )
        train_model(model, stage1_samples, val_samples, cfg1, device, args.seed)
        latest = Path(cfg1["paths"]["checkpoint_dir"]) / "latest.pt"
        stage1_checkpoint = CheckpointManager.load(str(latest), device=device)
        model.load_state_dict(stage1_checkpoint["model_state_dict"])

        cfg2 = prepare_cfg(
            base_cfg,
            args.run_name,
            strategy_name,
            "stage2",
            epochs=args.stage2_epochs,
            lr=0.001,
        )
        train_model(model, train_samples, val_samples, cfg2, device, args.seed + 1)
        checkpoint, test_metrics = evaluate_best(cfg2, test_samples, device, args.seed)
        rows.append(
            row(
                strategy_name,
                preprocessing,
                "stage2",
                train_samples,
                val_samples,
                test_samples,
                stage1_samples,
                cfg2,
                checkpoint,
                test_metrics,
            )
        )
        write_csv(output, rows)

    write_report(Path(args.report), rows)
    print(json.dumps(rows, indent=2))
    print(f"Wrote results: {args.output}")
    print(f"Wrote report: {args.report}")


if __name__ == "__main__":
    main()
