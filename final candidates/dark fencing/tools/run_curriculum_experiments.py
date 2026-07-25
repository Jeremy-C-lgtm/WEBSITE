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
):
    first_20, remaining_60 = stratified_take(train_pool, 0.25, seed)
    summarize("stage1 20% of all clips", first_20)
    summarize("stage2 disjoint 60% of all clips", remaining_60)

    model = build_model(base_cfg)
    cfg1 = stage_cfg(base_cfg, run_root, "stage1", epochs=18, lr=0.002, target=0.75)
    latest1 = train_stage(model, first_20, val_samples, cfg1, device, seed)
    load_model_checkpoint(model, latest1, device)

    cfg2 = stage_cfg(base_cfg, run_root, "stage2", epochs=25, lr=0.001, target=0.90)
    train_stage(model, remaining_60, val_samples, cfg2, device, seed + 1)
    result = evaluate_best(cfg2, test_samples, device)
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
        choices=["both", "20_then_60", "80_then_hard20"],
        default="both",
    )
    parser.add_argument(
        "--run-tag",
        default="original_420_20260620",
        help="Unique suffix used for logs and checkpoints.",
    )
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config, encoding="utf-8") as handle:
        base_cfg = yaml.safe_load(handle)
    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    all_samples = _discover_clips(Path(args.dataset))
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
