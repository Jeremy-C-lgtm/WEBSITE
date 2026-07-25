"""Run two staged-learning experiments without touching the held-out test set."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders_from_samples
from data.augmentations import build_transforms
from data.dataset import FencingDataset, IDX_TO_CLASS, _discover_clips, _split_samples
from data.preprocessing import resolve_preprocessed_dataset
from evaluation import Evaluator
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


def stratified_take(samples, fraction: float, seed: int):
    rng = random.Random(seed)
    selected = []
    remainder = []
    labels = sorted({label for _, label in samples})
    for label in labels:
        class_samples = [sample for sample in samples if sample[1] == label]
        rng.shuffle(class_samples)
        count = max(1, round(len(class_samples) * fraction))
        selected.extend(class_samples[:count])
        remainder.extend(class_samples[count:])
    rng.shuffle(selected)
    rng.shuffle(remainder)
    return selected, remainder


def summarize(name: str, samples):
    counts = {}
    for _, label in samples:
        key = IDX_TO_CLASS[label]
        counts[key] = counts.get(key, 0) + 1
    print(
        f"{name}: {len(samples)} clips ("
        + ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
        + ")"
    )


def stage_cfg(base_cfg, run_root: str, stage: str, epochs: int, lr: float, target: float):
    cfg = copy.deepcopy(base_cfg)
    cfg["training"]["epochs"] = epochs
    cfg["training"]["learning_rate"] = lr
    if target is None:
        cfg["training"].pop("stop_train_accuracy", None)
        cfg["training"].pop("stop_train_accuracy_patience", None)
    else:
        cfg["training"]["stop_train_accuracy"] = target
        cfg["training"]["stop_train_accuracy_patience"] = 2
    cfg["model"]["freeze_backbone_epochs"] = 2 if stage.endswith("stage1") else 0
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
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        class_weights=class_weights,
        device=device,
    )
    trainer.train()
    return Path(cfg["paths"]["checkpoint_dir"]) / "latest.pt"


def load_model_checkpoint(model, checkpoint_path: Path, device):
    checkpoint = CheckpointManager.load(str(checkpoint_path), device=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def rank_hard_samples(model, samples, cfg, device):
    dataset = FencingDataset(
        samples,
        transform=build_transforms(cfg, "val"),
        num_frames=cfg["data"]["num_frames"],
        sampling_mode="eval",
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    ranked = []
    model.eval()
    with torch.inference_mode():
        for sample, (clips, labels) in zip(samples, loader):
            clips = clips.to(device)
            labels = labels.to(device)
            logits = model(clips)
            loss = F.cross_entropy(logits, labels).item()
            predicted = int(logits.argmax(dim=1).item())
            ranked.append((predicted != int(labels.item()), loss, sample))
    ranked.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [sample for _, _, sample in ranked]


def evaluate_best(cfg, test_samples, device):
    best_path = Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"
    checkpoint = CheckpointManager.load(str(best_path), device=device)
    model = build_model(cfg).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    _, _, test_loader, _ = build_dataloaders_from_samples(
        # This loader is not consumed; a non-empty list avoids RandomSampler's
        # empty-dataset restriction while the held-out loader is constructed.
        train_samples=test_samples,
        val_samples=test_samples,
        test_samples=test_samples,
        cfg=cfg,
        seed=42,
    )
    metrics = Evaluator(cfg, device).evaluate(model, test_loader, split="test")
    return {
        "best_epoch": checkpoint["epoch"],
        "best_val_accuracy": checkpoint["metrics"].get("val_accuracy"),
        "best_val_f1_macro": checkpoint["metrics"].get("val_f1_macro"),
        **metrics,
    }


def write_summary(run_root: str, payload: dict):
    path = Path("logs") / run_root / "summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


def experiment_20_then_60(
    base_cfg,
    train_pool,
    val_samples,
    test_samples,
    device,
    seed,
    run_root,
    stage1_epochs=18,
    stage2_epochs=25,
    stage2_target=0.90,
    stage1_pool_fraction=0.25,
    stage1_lr=0.002,
    stage2_lr=0.001,
):
    first_20, remaining_60 = stratified_take(train_pool, stage1_pool_fraction, seed)
    summarize("stage1 selected training subset", first_20)
    summarize("stage2 disjoint remaining training subset", remaining_60)

    model = build_model(base_cfg)
    cfg1 = stage_cfg(
        base_cfg, run_root, "stage1", epochs=stage1_epochs, lr=stage1_lr, target=0.75
    )
    latest1 = train_stage(model, first_20, val_samples, cfg1, device, seed)
    load_model_checkpoint(model, latest1, device)

    cfg2 = stage_cfg(
        base_cfg,
        run_root,
        "stage2",
        epochs=stage2_epochs,
        lr=stage2_lr,
        target=stage2_target,
    )
    train_stage(model, remaining_60, val_samples, cfg2, device, seed + 1)
    result = evaluate_best(cfg2, test_samples, device)
    write_summary(run_root, result)


def experiment_20_then_60_then_hard20(
    base_cfg,
    train_pool,
    val_samples,
    test_samples,
    device,
    seed,
    run_root,
    stage1_epochs=18,
    stage2_epochs=24,
    stage3_epochs=8,
    stage1_pool_fraction=0.25,
    hard_fraction=0.20,
    stage1_lr=0.002,
    stage2_lr=0.002,
    stage3_lr=0.0002,
):
    first_20, remaining_60 = stratified_take(train_pool, stage1_pool_fraction, seed)
    summarize("stage1 selected training subset", first_20)
    summarize("stage2 disjoint remaining training subset", remaining_60)

    model = build_model(base_cfg)
    cfg1 = stage_cfg(
        base_cfg, run_root, "stage1", epochs=stage1_epochs, lr=stage1_lr, target=0.75
    )
    latest1 = train_stage(model, first_20, val_samples, cfg1, device, seed)
    load_model_checkpoint(model, latest1, device)

    cfg2 = stage_cfg(
        base_cfg, run_root, "stage2", epochs=stage2_epochs, lr=stage2_lr, target=None
    )
    train_stage(model, remaining_60, val_samples, cfg2, device, seed + 1)
    best2 = Path(cfg2["paths"]["checkpoint_dir"]) / "best.pt"
    load_model_checkpoint(model, best2, device)

    ranked = rank_hard_samples(model, train_pool, cfg2, device)
    hard_count = max(2, round(len(train_pool) * hard_fraction))
    hard_samples = ranked[:hard_count]
    summarize("stage3 hardest training clips", hard_samples)

    cfg3 = stage_cfg(
        base_cfg, run_root, "stage3_hard20", epochs=stage3_epochs, lr=stage3_lr, target=None
    )
    train_stage(model, hard_samples, val_samples, cfg3, device, seed + 2)
    result = evaluate_best(cfg3, test_samples, device)
    result["stage1_clips"] = len(first_20)
    result["stage2_clips"] = len(remaining_60)
    result["stage3_hard_clips"] = hard_count
    result["stage3_hard_fraction"] = hard_fraction
    write_summary(run_root, result)


def experiment_80_then_hard20(
    base_cfg,
    train_pool,
    val_samples,
    test_samples,
    device,
    seed,
    run_root,
):
    summarize("stage1 full 80% training pool", train_pool)

    model = build_model(base_cfg)
    cfg1 = stage_cfg(base_cfg, run_root, "stage1", epochs=25, lr=0.002, target=0.85)
    latest1 = train_stage(model, train_pool, val_samples, cfg1, device, seed)
    load_model_checkpoint(model, latest1, device)

    ranked = rank_hard_samples(model, train_pool, cfg1, device)
    hard_count = max(2, round(len(train_pool) * 0.20))
    hard_samples = ranked[:hard_count]
    summarize("stage2 hardest 20% of training pool", hard_samples)

    cfg2 = stage_cfg(base_cfg, run_root, "stage2", epochs=12, lr=0.0002, target=0.90)
    train_stage(model, hard_samples, val_samples, cfg2, device, seed + 1)
    result = evaluate_best(cfg2, test_samples, device)
    result["hard_clip_count"] = hard_count
    write_summary(run_root, result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--experiment",
        choices=["both", "20_then_60", "80_then_hard20", "20_then_60_then_hard20"],
        default="both",
    )
    parser.add_argument(
        "--run-tag",
        default="original_420_20260620",
        help="Unique suffix used for logs and checkpoints.",
    )
    parser.add_argument("--stage1-epochs", type=int, default=18)
    parser.add_argument("--stage2-epochs", type=int, default=25)
    parser.add_argument(
        "--fixed-stage2",
        action="store_true",
        help="Run every requested stage-2 epoch without accuracy-triggered stopping.",
    )
    parser.add_argument(
        "--stage1-pool-fraction",
        type=float,
        default=0.25,
        help=(
            "Fraction of the training pool used in stage 1. "
            "0.25 gives the old 20/60 all-data split; 0.375 gives 30/50."
        ),
    )
    parser.add_argument(
        "--model-dropout",
        type=float,
        default=None,
        help="Override model.dropout from the config.",
    )
    parser.add_argument(
        "--attention-dropout",
        type=float,
        default=None,
        help="Override model.attention_dropout from the config.",
    )
    parser.add_argument(
        "--stage1-lr",
        type=float,
        default=0.002,
        help="Learning rate for stage 1.",
    )
    parser.add_argument(
        "--stage2-lr",
        type=float,
        default=0.001,
        help="Learning rate for stage 2.",
    )
    parser.add_argument(
        "--stage3-epochs",
        type=int,
        default=8,
        help="Epochs for the optional hard-sample refinement stage.",
    )
    parser.add_argument(
        "--stage3-lr",
        type=float,
        default=0.0002,
        help="Learning rate for the optional hard-sample refinement stage.",
    )
    parser.add_argument(
        "--hard-fraction",
        type=float,
        default=0.20,
        help="Fraction of the training pool used for hard-sample refinement.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config, encoding="utf-8") as handle:
        base_cfg = yaml.safe_load(handle)
    if args.model_dropout is not None:
        base_cfg["model"]["dropout"] = args.model_dropout
    if args.attention_dropout is not None:
        base_cfg["model"]["attention_dropout"] = args.attention_dropout
    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    dataset_root = resolve_preprocessed_dataset(
        dataset_root=args.dataset,
        cfg=base_cfg,
        device=args.device,
    )
    all_samples = _discover_clips(Path(dataset_root))
    train_pool, val_samples, test_samples = _split_samples(
        all_samples,
        train_ratio=0.80,
        val_ratio=0.10,
        seed=args.seed,
    )
    summarize("frozen train pool", train_pool)
    summarize("frozen validation", val_samples)
    summarize("frozen held-out test", test_samples)

    if args.experiment in {"both", "20_then_60"}:
        experiment_20_then_60(
            base_cfg,
            train_pool,
            val_samples,
            test_samples,
            device,
            args.seed,
            run_root=f"rocm_curriculum_20_then_60_{args.run_tag}",
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            stage2_target=None if args.fixed_stage2 else 0.90,
            stage1_pool_fraction=args.stage1_pool_fraction,
            stage1_lr=args.stage1_lr,
            stage2_lr=args.stage2_lr,
        )
    if args.experiment == "20_then_60_then_hard20":
        experiment_20_then_60_then_hard20(
            base_cfg,
            train_pool,
            val_samples,
            test_samples,
            device,
            args.seed,
            run_root=f"rocm_curriculum_20_60_hard20_{args.run_tag}",
            stage1_epochs=args.stage1_epochs,
            stage2_epochs=args.stage2_epochs,
            stage3_epochs=args.stage3_epochs,
            stage1_pool_fraction=args.stage1_pool_fraction,
            hard_fraction=args.hard_fraction,
            stage1_lr=args.stage1_lr,
            stage2_lr=args.stage2_lr,
            stage3_lr=args.stage3_lr,
        )
    if args.experiment in {"both", "80_then_hard20"}:
        experiment_80_then_hard20(
            base_cfg,
            train_pool,
            val_samples,
            test_samples,
            device,
            args.seed,
            run_root=f"rocm_curriculum_80_then_hard20_{args.run_tag}",
        )


if __name__ == "__main__":
    main()
