"""Run hard-clip-train-only curriculum experiments.

The clips listed in the quarantine manifest are kept in the training pool and
explicitly removed from validation/test. This lets suspicious or difficult
clips contribute learning signal without inflating or poisoning validation/test
metrics.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders_from_samples
from data.augmentations import build_transforms
from data.dataset import IDX_TO_CLASS, _discover_clips, _split_samples
from data.preprocessing import resolve_preprocessed_dataset
from data.sampling import sample_partitioned_items
from evaluation import Evaluator
from inference.predictor import FencingPredictor
from models import build_model
from train import resolve_device, validate_training_device
from training import Trainer
from utils.checkpoint import CheckpointManager


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_hard_rel_paths(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["clip"].replace("\\", "/") for row in csv.DictReader(handle)}


def rel_clip(path: Path, dataset_root: Path) -> str:
    return path.relative_to(dataset_root).as_posix()


def force_hard_to_train(samples, dataset_root: Path, hard_rels: set[str], seed: int):
    train, val, test = _split_samples(samples, train_ratio=0.80, val_ratio=0.10, seed=seed)
    hard_samples = [sample for sample in samples if rel_clip(sample[0], dataset_root) in hard_rels]
    hard_keys = {rel_clip(path, dataset_root) for path, _ in hard_samples}
    train_keys = {rel_clip(path, dataset_root) for path, _ in train}
    train = train + [sample for sample in hard_samples if rel_clip(sample[0], dataset_root) not in train_keys]
    val = [sample for sample in val if rel_clip(sample[0], dataset_root) not in hard_keys]
    test = [sample for sample in test if rel_clip(sample[0], dataset_root) not in hard_keys]
    rng = random.Random(seed)
    rng.shuffle(train)
    return train, val, test, hard_samples


def stratified_take(samples, fraction: float, seed: int):
    rng = random.Random(seed)
    selected = []
    remainder = []
    for label in sorted({label for _, label in samples}):
        class_samples = [sample for sample in samples if sample[1] == label]
        rng.shuffle(class_samples)
        count = max(1, round(len(class_samples) * fraction))
        selected.extend(class_samples[:count])
        remainder.extend(class_samples[count:])
    rng.shuffle(selected)
    rng.shuffle(remainder)
    return selected, remainder


def counts(samples):
    counter = Counter(label for _, label in samples)
    return {IDX_TO_CLASS[idx]: counter[idx] for idx in sorted(IDX_TO_CLASS)}


def stage_cfg(base_cfg, run_root: str, stage: str, epochs: int, lr: float, target: float | None):
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["epochs"] = epochs
    cfg["training"]["learning_rate"] = lr
    if target is None:
        cfg["training"].pop("stop_train_accuracy", None)
        cfg["training"].pop("stop_train_accuracy_patience", None)
    else:
        cfg["training"]["stop_train_accuracy"] = target
        cfg["training"]["stop_train_accuracy_patience"] = 2
    cfg["model"]["freeze_backbone_epochs"] = 2 if stage == "stage1" else 0
    cfg["paths"]["checkpoint_dir"] = f"checkpoints/{run_root}/{stage}"
    cfg["paths"]["log_dir"] = f"logs/{run_root}/{stage}"
    return cfg


def train_stage(model, train_samples, val_samples, cfg, device, seed):
    train_loader, val_loader, _, class_weights = build_dataloaders_from_samples(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=None,
        cfg=cfg,
        seed=seed,
    )
    trainer = Trainer(model, train_loader, val_loader, cfg, class_weights=class_weights, device=device)
    trainer.train()
    return Path(cfg["paths"]["checkpoint_dir"]) / "latest.pt"


def evaluate_checkpoint(cfg, checkpoint_path: Path, test_samples, device, seed: int):
    checkpoint = CheckpointManager.load(str(checkpoint_path), device=device)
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


def true_label_from_external_name(name: str) -> str:
    base = name.lower().split("_", 1)[1] if "_" in name else name.lower()
    if "r" in base:
        return "person_b"
    if "l" in base:
        return "person_a"
    raise ValueError(f"Cannot infer l/r label from {name}")


def evaluate_external_test12_13(checkpoint_path: Path, external_root: Path, out_dir: Path):
    predictor = FencingPredictor.from_checkpoint(str(checkpoint_path), device="cuda")
    rows = []
    correct = 0
    clips = sorted([p for p in external_root.iterdir() if p.is_dir()], key=lambda p: p.name.lower())
    for clip in clips:
        result = predictor.predict_from_dir(clip)
        true_label = true_label_from_external_name(clip.name)
        ok = result.predicted_label == true_label
        correct += int(ok)
        probs = result.probabilities
        rows.append(
            {
                "clip": clip.name,
                "true_label": true_label,
                "pred_label": result.predicted_label,
                "correct": int(ok),
                "confidence": result.confidence,
                "prob_person_a": probs.get("person_a", 0.0),
                "prob_person_b": probs.get("person_b", 0.0),
                "frame_count": len(list(clip.glob("*.jpg"))) + len(list(clip.glob("*.png"))),
            }
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "test12_13_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "test12_13_total": len(rows),
        "test12_13_correct": correct,
        "test12_13_accuracy": correct / len(rows) if rows else 0.0,
        "test12_13_pred_person_a": sum(1 for row in rows if row["pred_label"] == "person_a"),
        "test12_13_pred_person_b": sum(1 for row in rows if row["pred_label"] == "person_b"),
    }


def run_variant(args, variant: dict, train_pool, val_samples, test_samples, device):
    cfg = copy.deepcopy(variant["cfg"])
    cfg["model"]["dropout"] = variant.get("dropout", cfg["model"].get("dropout", 0.3))
    cfg["model"]["attention_dropout"] = variant.get(
        "attention_dropout", cfg["model"].get("attention_dropout", 0.1)
    )
    cfg["training"]["weight_decay"] = variant.get("weight_decay", cfg["training"].get("weight_decay", 1e-4))
    cfg["training"]["batch_size"] = variant.get("batch_size", cfg["training"].get("batch_size", 1))
    cfg["training"]["use_balanced_batches"] = variant.get("use_balanced_batches", False)
    cfg["training"]["use_class_weights"] = variant.get("use_class_weights", cfg["training"].get("use_class_weights", True))
    cfg["training"]["use_weighted_sampler"] = False

    run_root = f"{args.run_prefix}_{variant['name']}"
    first_20, remaining_60 = stratified_take(train_pool, args.stage1_pool_fraction, args.seed)
    print(f"\n=== {variant['name']} ===")
    print(f"stage1: {len(first_20)} {counts(first_20)}")
    print(f"stage2: {len(remaining_60)} {counts(remaining_60)}")

    model = build_model(cfg)
    cfg1 = stage_cfg(cfg, run_root, "stage1", args.stage1_epochs, variant["stage1_lr"], target=0.75)
    latest1 = train_stage(model, first_20, val_samples, cfg1, device, args.seed)
    checkpoint = CheckpointManager.load(str(latest1), device=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    cfg2 = stage_cfg(cfg, run_root, "stage2", args.stage2_epochs, variant["stage2_lr"], target=None)
    train_stage(model, remaining_60, val_samples, cfg2, device, args.seed + 1)
    best_path = Path(cfg2["paths"]["checkpoint_dir"]) / "best.pt"
    best_checkpoint, test_metrics = evaluate_checkpoint(cfg2, best_path, test_samples, device, args.seed)

    external_metrics = {}
    if args.external_test12_13:
        external_metrics = evaluate_external_test12_13(
            best_path,
            Path(args.external_test12_13),
            Path("logs") / run_root / "external_test12_13",
        )

    result = {
        "variant": variant["name"],
        "run_root": run_root,
        "checkpoint": str(best_path),
        "stage1_lr": variant["stage1_lr"],
        "stage2_lr": variant["stage2_lr"],
        "dropout": cfg["model"]["dropout"],
        "attention_dropout": cfg["model"]["attention_dropout"],
        "batch_size": cfg["training"]["batch_size"],
        "use_balanced_batches": cfg["training"].get("use_balanced_batches", False),
        "use_class_weights": cfg["training"].get("use_class_weights", False),
        "best_epoch": best_checkpoint["epoch"],
        "best_val_accuracy": best_checkpoint["metrics"].get("val_accuracy"),
        "best_val_f1_macro": best_checkpoint["metrics"].get("val_f1_macro"),
        **test_metrics,
        **external_metrics,
    }
    summary_path = Path("logs") / run_root / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--hard-manifest", required=True)
    parser.add_argument("--base-config", required=True)
    parser.add_argument("--small-config", required=True)
    parser.add_argument("--external-test12-13")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-epochs", type=int, default=18)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--stage1-pool-fraction", type=float, default=0.25)
    parser.add_argument("--run-prefix", default="hard_train_only_dark50_20260724")
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    validate_training_device(device)

    with open(args.base_config, encoding="utf-8") as handle:
        base_cfg = yaml.safe_load(handle)
    with open(args.small_config, encoding="utf-8") as handle:
        small_cfg = yaml.safe_load(handle)

    dataset_root = Path(args.dataset).resolve()
    resolved_root = resolve_preprocessed_dataset(dataset_root, base_cfg, device=args.device)
    samples = _discover_clips(Path(resolved_root))
    hard_rels = load_hard_rel_paths(Path(args.hard_manifest))
    train_pool, val_samples, test_samples, hard_samples = force_hard_to_train(
        samples,
        Path(resolved_root),
        hard_rels,
        args.seed,
    )
    print(f"resolved dataset: {resolved_root}")
    print(f"hard train-only clips found: {len(hard_samples)} {counts(hard_samples)}")
    print(f"train: {len(train_pool)} {counts(train_pool)}")
    print(f"val: {len(val_samples)} {counts(val_samples)}")
    print(f"test: {len(test_samples)} {counts(test_samples)}")

    variants = [
        {
            "name": "baseline_dropout20_lr2e3",
            "cfg": base_cfg,
            "dropout": 0.20,
            "attention_dropout": 0.10,
            "stage1_lr": 0.002,
            "stage2_lr": 0.002,
            "batch_size": 1,
            "use_class_weights": True,
        },
        {
            "name": "balanced_batches_dropout20_lr2e3",
            "cfg": base_cfg,
            "dropout": 0.20,
            "attention_dropout": 0.10,
            "stage1_lr": 0.002,
            "stage2_lr": 0.002,
            "batch_size": 2,
            "use_balanced_batches": True,
            "use_class_weights": False,
        },
        {
            "name": "baseline_dropout20_lr1e3",
            "cfg": base_cfg,
            "dropout": 0.20,
            "attention_dropout": 0.10,
            "stage1_lr": 0.001,
            "stage2_lr": 0.001,
            "batch_size": 1,
            "use_class_weights": True,
        },
        {
            "name": "small_regularized_balanced_lr2e3",
            "cfg": small_cfg,
            "dropout": 0.20,
            "attention_dropout": 0.10,
            "stage1_lr": 0.002,
            "stage2_lr": 0.002,
            "batch_size": 2,
            "use_balanced_batches": True,
            "use_class_weights": False,
            "weight_decay": 3e-4,
        },
    ]

    results = []
    for variant in variants:
        results.append(run_variant(args, variant, train_pool, val_samples, test_samples, device))
        out_csv = Path("logs") / args.run_prefix / "aggregate_results.csv"
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = sorted({key for row in results for key in row})
        with out_csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)
        print(f"updated aggregate: {out_csv}")


if __name__ == "__main__":
    main()
