"""Cross-validate one-phase and two-phase training with/without preprocessing.

Runs four strategy families:
  - one_phase_original
  - one_phase_darkened
  - two_phase_original
  - two_phase_darkened

Each family uses stratified K-fold validation and appends fold-level metrics plus
aggregate mean/std rows to one CSV file.
"""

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
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders_from_samples
from data.dataset import IDX_TO_CLASS, _discover_clips
from data.preprocessing import resolve_preprocessed_dataset
from models import build_model
from train import resolve_device, validate_training_device
from training import Trainer
from utils.checkpoint import CheckpointManager


DETAIL_FIELDS = [
    "strategy",
    "phase",
    "preprocessing",
    "fold",
    "train_clips",
    "val_clips",
    "train_person_a",
    "train_person_b",
    "val_person_a",
    "val_person_b",
    "stage1_clips",
    "stage1_person_a",
    "stage1_person_b",
    "best_epoch",
    "best_val_accuracy",
    "best_val_f1_macro",
    "best_val_loss",
    "val_pred_count_person_a",
    "val_true_count_person_a",
    "val_pred_count_person_b",
    "val_true_count_person_b",
    "val_precision_person_a",
    "val_recall_person_a",
    "val_f1_person_a",
    "val_precision_person_b",
    "val_recall_person_b",
    "val_f1_person_b",
    "checkpoint",
    "log_dir",
]

AGG_FIELDS = [
    "strategy",
    "phase",
    "preprocessing",
    "folds_completed",
    "mean_best_val_accuracy",
    "std_best_val_accuracy",
    "mean_best_val_f1_macro",
    "std_best_val_f1_macro",
    "mean_val_recall_person_a",
    "mean_val_recall_person_b",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def counts(samples):
    result = {0: 0, 1: 0}
    for _, label in samples:
        result[label] = result.get(label, 0) + 1
    return result


def stratified_take(samples, fraction: float, seed: int):
    rng = random.Random(seed)
    selected = []
    labels = sorted({label for _, label in samples})
    for label in labels:
        class_samples = [sample for sample in samples if sample[1] == label]
        rng.shuffle(class_samples)
        count = max(1, round(len(class_samples) * fraction))
        selected.extend(class_samples[:count])
    rng.shuffle(selected)
    return selected


def without_preprocessing(cfg: dict[str, Any]) -> dict[str, Any]:
    updated = copy.deepcopy(cfg)
    updated.setdefault("data", {}).setdefault("preprocessing", {})["enabled"] = False
    return updated


def load_best(checkpoint_path: Path):
    checkpoint = CheckpointManager.load(str(checkpoint_path), device=torch.device("cpu"))
    return checkpoint.get("epoch", ""), checkpoint.get("metrics", {})


def append_rows(path: Path, fields: list[str], rows: list[dict[str, Any]]):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def run_training(model, train_samples, val_samples, cfg, device, seed):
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


def stage_cfg(base_cfg, run_name, strategy, fold, phase, epochs, lr=None, stop_target=None):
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
    cfg["model"]["freeze_backbone_epochs"] = 2 if phase == "stage1" else 0
    root = f"{run_name}/{strategy}/fold_{fold}/{phase}"
    cfg["paths"]["checkpoint_dir"] = f"checkpoints/{root}"
    cfg["paths"]["log_dir"] = f"logs/{root}"
    return cfg


def fold_row(strategy, phase, preprocessing, fold, train_samples, val_samples, stage1_samples, cfg):
    checkpoint_path = Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"
    best_epoch, metrics = load_best(checkpoint_path)
    train_counts = counts(train_samples)
    val_counts = counts(val_samples)
    stage1_counts = counts(stage1_samples) if stage1_samples else {0: 0, 1: 0}
    return {
        "strategy": strategy,
        "phase": phase,
        "preprocessing": preprocessing,
        "fold": fold,
        "train_clips": len(train_samples),
        "val_clips": len(val_samples),
        "train_person_a": train_counts.get(0, 0),
        "train_person_b": train_counts.get(1, 0),
        "val_person_a": val_counts.get(0, 0),
        "val_person_b": val_counts.get(1, 0),
        "stage1_clips": len(stage1_samples) if stage1_samples else "",
        "stage1_person_a": stage1_counts.get(0, 0) if stage1_samples else "",
        "stage1_person_b": stage1_counts.get(1, 0) if stage1_samples else "",
        "best_epoch": best_epoch,
        "best_val_accuracy": metrics.get("val_accuracy", ""),
        "best_val_f1_macro": metrics.get("val_f1_macro", ""),
        "best_val_loss": metrics.get("val_loss", ""),
        "val_pred_count_person_a": metrics.get("val_pred_count_person_a", ""),
        "val_true_count_person_a": metrics.get("val_true_count_person_a", ""),
        "val_pred_count_person_b": metrics.get("val_pred_count_person_b", ""),
        "val_true_count_person_b": metrics.get("val_true_count_person_b", ""),
        "val_precision_person_a": metrics.get("val_precision_person_a", ""),
        "val_recall_person_a": metrics.get("val_recall_person_a", ""),
        "val_f1_person_a": metrics.get("val_f1_person_a", ""),
        "val_precision_person_b": metrics.get("val_precision_person_b", ""),
        "val_recall_person_b": metrics.get("val_recall_person_b", ""),
        "val_f1_person_b": metrics.get("val_f1_person_b", ""),
        "checkpoint": str(checkpoint_path),
        "log_dir": cfg["paths"]["log_dir"],
    }


def aggregate_rows(rows):
    grouped = {}
    for row in rows:
        key = (row["strategy"], row["phase"], row["preprocessing"])
        grouped.setdefault(key, []).append(row)

    result = []
    for (strategy, phase, preprocessing), items in grouped.items():
        def vals(name):
            return [float(item[name]) for item in items if item.get(name) not in {"", None}]

        acc = vals("best_val_accuracy")
        f1 = vals("best_val_f1_macro")
        recall_a = vals("val_recall_person_a")
        recall_b = vals("val_recall_person_b")
        result.append(
            {
                "strategy": strategy,
                "phase": phase,
                "preprocessing": preprocessing,
                "folds_completed": len(items),
                "mean_best_val_accuracy": np.mean(acc) if acc else "",
                "std_best_val_accuracy": np.std(acc, ddof=0) if acc else "",
                "mean_best_val_f1_macro": np.mean(f1) if f1 else "",
                "std_best_val_f1_macro": np.std(f1, ddof=0) if f1 else "",
                "mean_val_recall_person_a": np.mean(recall_a) if recall_a else "",
                "mean_val_recall_person_b": np.mean(recall_b) if recall_b else "",
            }
        )
    return result


def write_report(path: Path, detail_rows, aggregate):
    best = sorted(
        aggregate,
        key=lambda row: float(row["mean_best_val_f1_macro"] or 0.0),
        reverse=True,
    )
    lines = [
        "# Cross-Validation Strategy Report",
        "",
        "This report compares one-phase and two-phase training with and without darkening.",
        "Evidence is drawn from the fold-level validation metrics in the companion CSV files.",
        "",
        "## Ranking By Mean Validation F1",
        "",
    ]
    for row in best:
        lines.append(
            "- {strategy} ({preprocessing}): mean val F1={f1:.4f}, "
            "mean val acc={acc:.4f}, folds={folds}".format(
                strategy=row["strategy"],
                preprocessing=row["preprocessing"],
                f1=float(row["mean_best_val_f1_macro"] or 0.0),
                acc=float(row["mean_best_val_accuracy"] or 0.0),
                folds=row["folds_completed"],
            )
        )
    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Compare mean validation F1 before accuracy; F1 shows whether both classes are being learned.",
            "- Check `val_pred_count_person_a` and `val_pred_count_person_b` in the detail CSV for collapse.",
            "- Compare recall for person_a and person_b to detect directional bias.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="training data")
    parser.add_argument("--config", default="configs/rocm_curriculum_dark50_420_adamw_lr2e3.yaml")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=10)
    parser.add_argument("--stage1-epochs", type=int, default=18)
    parser.add_argument("--stage2-epochs", type=int, default=24)
    parser.add_argument("--one-phase-epochs", type=int, default=24)
    parser.add_argument("--stage1-fraction", type=float, default=0.20)
    parser.add_argument("--run-name", default="strategy_cv_20260708")
    parser.add_argument("--detail-csv", default="logs/strategy_cv_20260708/detail.csv")
    parser.add_argument("--aggregate-csv", default="logs/strategy_cv_20260708/aggregate.csv")
    parser.add_argument("--report", default="logs/strategy_cv_20260708/report.md")
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config, encoding="utf-8") as handle:
        dark_cfg = yaml.safe_load(handle)
    original_cfg = without_preprocessing(dark_cfg)

    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    strategies = [
        ("one_phase_original", "one_phase", "original", original_cfg, args.dataset),
        ("one_phase_darkened", "one_phase", "darkened", dark_cfg, args.dataset),
        ("two_phase_original", "two_phase", "original", original_cfg, args.dataset),
        ("two_phase_darkened", "two_phase", "darkened", dark_cfg, args.dataset),
    ]

    all_detail_rows = []
    Path(args.detail_csv).unlink(missing_ok=True)
    Path(args.aggregate_csv).unlink(missing_ok=True)

    for strategy_name, phase_kind, preprocessing, cfg, dataset_root in strategies:
        print(f"\n=== Strategy: {strategy_name} ===")
        resolved_root = resolve_preprocessed_dataset(dataset_root, cfg, device=args.device)
        samples = _discover_clips(Path(resolved_root))
        labels = [label for _, label in samples]
        splitter = StratifiedKFold(
            n_splits=args.folds,
            shuffle=True,
            random_state=args.seed,
        )

        for fold, (train_idx, val_idx) in enumerate(splitter.split(samples, labels), start=1):
            fold_train = [samples[i] for i in train_idx]
            fold_val = [samples[i] for i in val_idx]
            print(
                f"\n{strategy_name} fold {fold}/{args.folds}: "
                f"train={len(fold_train)} val={len(fold_val)}"
            )

            if phase_kind == "one_phase":
                fold_cfg = stage_cfg(
                    cfg,
                    args.run_name,
                    strategy_name,
                    fold,
                    "one_phase",
                    epochs=args.one_phase_epochs,
                    lr=cfg["training"]["learning_rate"],
                )
                model = build_model(fold_cfg)
                run_training(model, fold_train, fold_val, fold_cfg, device, args.seed + fold)
                row = fold_row(
                    strategy_name,
                    "one_phase",
                    preprocessing,
                    fold,
                    fold_train,
                    fold_val,
                    [],
                    fold_cfg,
                )
                all_detail_rows.append(row)
                append_rows(Path(args.detail_csv), DETAIL_FIELDS, [row])
                continue

            stage1_samples = stratified_take(
                fold_train,
                args.stage1_fraction,
                seed=args.seed + fold,
            )
            model = build_model(cfg)
            cfg1 = stage_cfg(
                cfg,
                args.run_name,
                strategy_name,
                fold,
                "stage1",
                epochs=args.stage1_epochs,
                lr=cfg["training"]["learning_rate"],
                stop_target=0.75,
            )
            run_training(model, stage1_samples, fold_val, cfg1, device, args.seed + fold)
            latest1 = Path(cfg1["paths"]["checkpoint_dir"]) / "latest.pt"
            checkpoint = CheckpointManager.load(str(latest1), device=device)
            model.load_state_dict(checkpoint["model_state_dict"])

            cfg2 = stage_cfg(
                cfg,
                args.run_name,
                strategy_name,
                fold,
                "stage2",
                epochs=args.stage2_epochs,
                lr=0.001,
                stop_target=None,
            )
            run_training(model, fold_train, fold_val, cfg2, device, args.seed + 1000 + fold)
            row = fold_row(
                strategy_name,
                "stage2",
                preprocessing,
                fold,
                fold_train,
                fold_val,
                stage1_samples,
                cfg2,
            )
            all_detail_rows.append(row)
            append_rows(Path(args.detail_csv), DETAIL_FIELDS, [row])

    aggregate = aggregate_rows(all_detail_rows)
    append_rows(Path(args.aggregate_csv), AGG_FIELDS, aggregate)
    write_report(Path(args.report), all_detail_rows, aggregate)
    print("\nAggregate results:")
    print(json.dumps(aggregate, indent=2))
    print(f"Wrote detail CSV: {args.detail_csv}")
    print(f"Wrote aggregate CSV: {args.aggregate_csv}")
    print(f"Wrote report: {args.report}")


if __name__ == "__main__":
    main()
