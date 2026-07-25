"""Train with source-aware test12/test13 adaptation.

Setup:
- normal 20-frame sampler from the config
- 50% darkened canonical dataset
- 40 hard clips forced into train only
- 16 balanced test12/test13-style clips added to training
- remaining test12/test13-style clips held out for external evaluation
- balanced batches, 20 -> 60 curriculum
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders_from_samples
from data.dataset import IDX_TO_CLASS, _discover_clips, _split_samples
from data.preprocessing import resolve_preprocessed_dataset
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


def counts(samples):
    counter = Counter(label for _, label in samples)
    return {IDX_TO_CLASS[idx]: counter[idx] for idx in sorted(IDX_TO_CLASS)}


def load_hard_rels(path: Path) -> set[str]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["clip"].replace("\\", "/") for row in csv.DictReader(handle)}


def rel_clip(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def split_canonical(samples, root: Path, hard_rels: set[str], seed: int):
    hard_samples = [sample for sample in samples if rel_clip(sample[0], root) in hard_rels]
    hard_keys = {rel_clip(path, root) for path, _ in hard_samples}
    normal_samples = [sample for sample in samples if rel_clip(sample[0], root) not in hard_keys]
    train, val, test = _split_samples(normal_samples, train_ratio=0.80, val_ratio=0.10, seed=seed)
    rng = random.Random(seed)
    train = train + hard_samples
    rng.shuffle(train)
    return train, val, test, hard_samples


def external_label(name: str) -> int:
    base = name.lower().split("_", 1)[1] if "_" in name else name.lower()
    if "r" in base:
        return 1
    if "l" in base:
        return 0
    raise ValueError(f"Cannot infer label from external clip name: {name}")


def external_source(name: str) -> str:
    lowered = name.lower()
    if lowered.startswith("test12_"):
        return "test12"
    if lowered.startswith("test13_"):
        return "test13"
    return "unknown"


def split_external(external_root: Path, seed: int, train_per_source_label: int = 4):
    samples = [(path, external_label(path.name)) for path in external_root.iterdir() if path.is_dir()]
    groups = defaultdict(list)
    for sample in samples:
        path, label = sample
        groups[(external_source(path.name), label)].append(sample)

    rng = random.Random(seed)
    train = []
    holdout = []
    rows = []
    for key in sorted(groups):
        group = groups[key][:]
        rng.shuffle(group)
        selected = group[:train_per_source_label]
        remaining = group[train_per_source_label:]
        train.extend(selected)
        holdout.extend(remaining)
    for split_name, split_samples in [("train", train), ("holdout", holdout)]:
        for path, label in sorted(split_samples, key=lambda item: item[0].name.lower()):
            rows.append(
                {
                    "split": split_name,
                    "clip": path.name,
                    "source": external_source(path.name),
                    "label": IDX_TO_CLASS[label],
                }
            )
    return train, holdout, samples, rows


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


def evaluate_split(cfg, checkpoint_path: Path, samples, device, seed: int, split_name: str):
    checkpoint = CheckpointManager.load(str(checkpoint_path), device=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, _, loader, _ = build_dataloaders_from_samples(
        train_samples=samples,
        val_samples=samples,
        test_samples=samples,
        cfg=cfg,
        seed=seed,
    )
    return checkpoint, Evaluator(cfg, device).evaluate(model, loader, split=split_name)


def predict_external(checkpoint_path: Path, samples, out_path: Path):
    predictor = FencingPredictor.from_checkpoint(str(checkpoint_path), device="cuda")
    rows = []
    correct = 0
    for path, label in sorted(samples, key=lambda item: item[0].name.lower()):
        result = predictor.predict_from_dir(path)
        true_label = IDX_TO_CLASS[label]
        ok = result.predicted_label == true_label
        correct += int(ok)
        rows.append(
            {
                "clip": path.name,
                "source": external_source(path.name),
                "true_label": true_label,
                "pred_label": result.predicted_label,
                "correct": int(ok),
                "confidence": result.confidence,
                "prob_person_a": result.probabilities.get("person_a", 0.0),
                "prob_person_b": result.probabilities.get("person_b", 0.0),
            }
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return {
        "correct": correct,
        "total": len(rows),
        "accuracy": correct / len(rows) if rows else 0.0,
        "pred_person_a": sum(1 for row in rows if row["pred_label"] == "person_a"),
        "pred_person_b": sum(1 for row in rows if row["pred_label"] == "person_b"),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--external-root", required=True)
    parser.add_argument("--hard-manifest", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-root", default="source_aware_test12_13_balanced_dark50_20260725")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stage1-epochs", type=int, default=18)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--train-per-source-label", type=int, default=4)
    args = parser.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    validate_training_device(device)

    with open(args.config, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["model"]["dropout"] = 0.20
    cfg["model"]["attention_dropout"] = 0.10
    cfg["training"]["batch_size"] = 2
    cfg["training"]["use_balanced_batches"] = True
    cfg["training"]["use_class_weights"] = False
    cfg["training"]["use_weighted_sampler"] = False

    resolved_root = resolve_preprocessed_dataset(args.dataset, cfg, device=args.device)
    canonical_samples = _discover_clips(Path(resolved_root))
    canonical_train, canonical_val, canonical_test, hard_samples = split_canonical(
        canonical_samples,
        Path(resolved_root),
        load_hard_rels(Path(args.hard_manifest)),
        args.seed,
    )
    external_train, external_holdout, external_all, external_rows = split_external(
        Path(args.external_root),
        args.seed,
        train_per_source_label=args.train_per_source_label,
    )

    train_pool = canonical_train + external_train
    first_20, remaining_60 = stratified_take(train_pool, 0.25, args.seed)

    print(f"resolved canonical dataset: {resolved_root}")
    print(f"hard train-only: {len(hard_samples)} {counts(hard_samples)}")
    print(f"external train: {len(external_train)} {counts(external_train)}")
    print(f"external holdout: {len(external_holdout)} {counts(external_holdout)}")
    print(f"canonical val: {len(canonical_val)} {counts(canonical_val)}")
    print(f"canonical test: {len(canonical_test)} {counts(canonical_test)}")
    print(f"stage1: {len(first_20)} {counts(first_20)}")
    print(f"stage2: {len(remaining_60)} {counts(remaining_60)}")

    log_root = Path("logs") / args.run_root
    log_root.mkdir(parents=True, exist_ok=True)
    with (log_root / "external_split.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split", "clip", "source", "label"])
        writer.writeheader()
        writer.writerows(external_rows)

    model = build_model(cfg)
    cfg1 = stage_cfg(cfg, args.run_root, "stage1", args.stage1_epochs, args.lr, target=0.75)
    latest1 = train_stage(model, first_20, canonical_val, cfg1, device, args.seed)
    checkpoint = CheckpointManager.load(str(latest1), device=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    cfg2 = stage_cfg(cfg, args.run_root, "stage2", args.stage2_epochs, args.lr, target=None)
    train_stage(model, remaining_60, canonical_val, cfg2, device, args.seed + 1)

    best_path = Path(cfg2["paths"]["checkpoint_dir"]) / "best.pt"
    best_checkpoint, canonical_test_metrics = evaluate_split(
        cfg2, best_path, canonical_test, device, args.seed, "test"
    )
    external_holdout_metrics = predict_external(
        best_path,
        external_holdout,
        log_root / "external_holdout_predictions.csv",
    )
    external_all_metrics = predict_external(
        best_path,
        external_all,
        log_root / "external_all_predictions.csv",
    )

    summary = {
        "run_root": args.run_root,
        "checkpoint": str(best_path),
        "best_epoch": best_checkpoint["epoch"],
        "best_val_accuracy": best_checkpoint["metrics"].get("val_accuracy"),
        "best_val_f1_macro": best_checkpoint["metrics"].get("val_f1_macro"),
        "canonical_test": canonical_test_metrics,
        "external_holdout": external_holdout_metrics,
        "external_all": external_all_metrics,
        "hard_train_only_count": len(hard_samples),
        "external_train_count": len(external_train),
        "external_holdout_count": len(external_holdout),
    }
    (log_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
