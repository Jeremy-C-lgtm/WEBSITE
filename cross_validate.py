"""
Run quick stratified cross-validation on the train+validation development pool.

The held-out test split from the normal project split is left unused. Each fold
starts from a fresh model initialization and writes fold-specific logs and
checkpoints so runs do not overwrite each other.

Usage:
    python cross_validate.py --dataset "training data" --config configs/default.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedKFold

from data import build_dataloaders_from_samples
from data.dataset import IDX_TO_CLASS, _discover_clips, _split_samples
from models import build_model
from train import resolve_device, validate_training_device
from training import Trainer


SUMMARY_FIELDS = [
    "fold",
    "train_clips",
    "val_clips",
    "accuracy",
    "f1_macro",
    "recall_person_a",
    "recall_person_b",
    "best_epoch",
    "best_metric",
]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _labels(samples):
    return [label for _, label in samples]


def _summarize_split(name: str, samples):
    counts = {IDX_TO_CLASS.get(label, str(label)): 0 for label in sorted(set(_labels(samples)))}
    for _, label in samples:
        counts[IDX_TO_CLASS.get(label, str(label))] = counts.get(
            IDX_TO_CLASS.get(label, str(label)),
            0,
        ) + 1
    text = ", ".join(f"{label}={count}" for label, count in sorted(counts.items()))
    print(f"{name}: {len(samples)} clips ({text})")


def _load_best_metrics(checkpoint_path: Path) -> dict[str, Any]:
    if not checkpoint_path.exists():
        return {}
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metrics = checkpoint.get("metrics", {})
    return {
        "best_epoch": checkpoint.get("epoch", ""),
        "best_metric": metrics.get("val_f1_macro", ""),
        "accuracy": metrics.get("val_accuracy", ""),
        "f1_macro": metrics.get("val_f1_macro", ""),
        "recall_person_a": metrics.get("val_recall_person_a", ""),
        "recall_person_b": metrics.get("val_recall_person_b", ""),
    }


def _write_summary(rows, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _print_mean_std(rows):
    metric_keys = ["accuracy", "f1_macro", "recall_person_a", "recall_person_b"]
    print("\nCross-validation summary:")
    for key in metric_keys:
        values = [float(row[key]) for row in rows if row.get(key) != ""]
        if not values:
            print(f"  {key}: no completed folds")
            continue
        print(f"  {key}: mean={np.mean(values):.4f}  std={np.std(values, ddof=0):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Stratified K-fold development-pool CV")
    parser.add_argument("--dataset", required=True, help="Dataset root directory")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument("--device", default="auto", help="Device: auto | cpu | cuda | mps")
    parser.add_argument("--folds", type=int, default=3, help="Number of stratified folds")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output",
        default="logs/cross_validation_metrics.csv",
        help="CSV path for fold metrics",
    )
    parser.add_argument(
        "--run-name",
        default="cross_validation",
        help="Subdirectory name under checkpoints/ and logs/",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Optional epoch override for quick CV smoke runs",
    )
    parser.add_argument(
        "--test-every",
        type=int,
        default=None,
        help="Also evaluate the frozen held-out test split every N epochs.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    all_samples = _discover_clips(Path(args.dataset))
    train_samples, val_samples, test_samples = _split_samples(
        all_samples,
        cfg["data"]["train_split"],
        cfg["data"]["val_split"],
        seed=args.seed,
    )
    dev_samples = train_samples + val_samples
    labels = _labels(dev_samples)

    if args.folds < 2:
        raise ValueError("--folds must be at least 2")
    min_class_count = min(labels.count(label) for label in set(labels))
    if args.folds > min_class_count:
        raise ValueError(
            f"--folds={args.folds} exceeds the smallest development-pool "
            f"class count ({min_class_count})."
        )

    print("Normal split used only to define the frozen test set:")
    _summarize_split("  development pool (train+val)", dev_samples)
    _summarize_split("  held-out test (unused)", test_samples)

    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows = []
    for fold_idx, (train_idx, val_idx) in enumerate(splitter.split(dev_samples, labels), start=1):
        print(f"\n=== Fold {fold_idx}/{args.folds} ===")
        fold_train = [dev_samples[i] for i in train_idx]
        fold_val = [dev_samples[i] for i in val_idx]
        _summarize_split("  train", fold_train)
        _summarize_split("  val", fold_val)

        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["paths"]["checkpoint_dir"] = str(
            Path(cfg["paths"]["checkpoint_dir"]) / args.run_name / f"fold_{fold_idx}"
        )
        fold_cfg["paths"]["log_dir"] = str(
            Path(cfg["paths"]["log_dir"]) / args.run_name / f"fold_{fold_idx}"
        )

        train_loader, val_loader, test_loader, class_weights = build_dataloaders_from_samples(
            train_samples=fold_train,
            val_samples=fold_val,
            test_samples=test_samples if args.test_every else None,
            cfg=fold_cfg,
            seed=args.seed + fold_idx,
        )

        model = build_model(fold_cfg)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"Model parameters: {n_params:.1f}M")

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            cfg=fold_cfg,
            class_weights=class_weights,
            device=device,
            test_loader=test_loader,
            test_every=args.test_every,
        )
        trainer.train()

        best_path = Path(fold_cfg["paths"]["checkpoint_dir"]) / "best.pt"
        best = _load_best_metrics(best_path)
        row = {
            "fold": fold_idx,
            "train_clips": len(fold_train),
            "val_clips": len(fold_val),
            **best,
        }
        rows.append(row)
        _write_summary(rows, Path(args.output))

    _print_mean_std(rows)
    print(f"\nWrote fold metrics to {args.output}")


if __name__ == "__main__":
    main()
