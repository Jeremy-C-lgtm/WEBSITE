"""Resume a checkpointed training run from latest.pt."""

from __future__ import annotations

import argparse
import platform
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders
from evaluation import Evaluator
from models import build_model
from training import Trainer
from utils.checkpoint import CheckpointManager
from utils.logger import TrainingLogger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_str)


def validate_training_device(device: torch.device):
    if device.type != "cuda":
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/ROCm device was requested, but torch.cuda.is_available() is False.")
    hip_version = getattr(torch.version, "hip", None)
    if hip_version is not None and platform.system() == "Windows":
        raise RuntimeError("Use WSL/Linux for ROCm GPU training.")


def optimizer_state_to_device(optimizer: torch.optim.Optimizer, device: torch.device):
    for state in optimizer.state.values():
        for key, value in list(state.items()):
            if torch.is_tensor(value):
                state[key] = value.to(device)


def main():
    parser = argparse.ArgumentParser(description="Resume training from a checkpoint.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-test", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device)
    validate_training_device(device)
    checkpoint = CheckpointManager.load(args.checkpoint, device=device)
    completed_epoch = int(checkpoint["epoch"])
    start_epoch = completed_epoch + 1

    train_loader, val_loader, test_loader, class_weights = build_dataloaders(
        dataset_root=args.dataset,
        cfg=cfg,
        seed=args.seed,
    )
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model_state_dict"])

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        class_weights=class_weights,
        device=device,
    )
    trainer.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    optimizer_state_to_device(trainer.optimizer, device)
    trainer.logger = TrainingLogger(log_dir=cfg["paths"]["log_dir"], resume_existing=True)

    best_path = Path(cfg["paths"]["checkpoint_dir"]) / "best.pt"
    if best_path.exists():
        best_checkpoint = CheckpointManager.load(str(best_path), device="cpu")
        best_metric = best_checkpoint.get("metrics", {}).get(cfg["evaluation"]["save_best_metric"])
        if best_metric is not None:
            trainer.checkpoint_mgr.best_value = best_metric
            trainer.checkpoint_mgr.best_path = best_path

    completed_steps = completed_epoch * len(train_loader)
    for _ in range(completed_steps):
        trainer.scheduler.step()

    print(f"Resuming from epoch {completed_epoch}; next epoch is {start_epoch}.")
    trainer.train(start_epoch=start_epoch)

    if args.skip_test:
        return

    print("\n=== Final Test Set Evaluation ===")
    evaluator = Evaluator(cfg, device)
    test_metrics = evaluator.evaluate(model, test_loader, split="test")
    print("\nTest metrics:")
    for key, value in sorted(test_metrics.items()):
        print(f"  {key}: {value:.4f}")


if __name__ == "__main__":
    main()
