"""
train.py — entry point for training the sabre fencing referee model.

Usage:
    python train.py --dataset /path/to/dataset
    python train.py --dataset /path/to/dataset --config configs/default.yaml
    python train.py --dataset /path/to/dataset --device cuda

Dataset layout expected:
    /path/to/dataset/
        person_a/
            clip_001/ frame_000.jpg ...
            clip_002/ ...
        person_b/
            ...
"""

import argparse
import platform
import random

import numpy as np
import torch
import yaml

from data import build_dataloaders
from data.preprocessing import resolve_preprocessed_dataset
from models import build_model
from training import Trainer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_str: str) -> torch.device:
    if device_str == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_str)


def validate_training_device(device: torch.device):
    """Fail fast for unsupported or unusable accelerator configurations."""
    if device.type != "cuda":
        return

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA/ROCm device was requested, but torch.cuda.is_available() is False."
        )

    hip_version = getattr(torch.version, "hip", None)
    if hip_version is not None and platform.system() == "Windows":
        raise RuntimeError(
            "ROCm GPU detection works on this Windows install, but AMD's ROCm "
            "7.2.1 Windows limitations state that ML training is not supported. "
            "Use a ROCm-supported Linux or WSL environment for GPU training."
        )


def main():
    parser = argparse.ArgumentParser(description="Train the sabre fencing referee model")
    parser.add_argument("--dataset", required=True, help="Path to dataset root directory")
    parser.add_argument("--config", default="configs/default.yaml", help="Config YAML path")
    parser.add_argument("--device", default="auto", help="Device: auto | cpu | cuda | mps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--skip-test",
        action="store_true",
        help="Train and validate only; leave the held-out test split unused.",
    )
    parser.add_argument(
        "--test-every",
        type=int,
        default=None,
        help="Also evaluate the held-out test split every N epochs during training.",
    )
    args = parser.parse_args()

    set_seed(args.seed)

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device)
    validate_training_device(device)
    print(f"Using device: {device}")

    dataset_root = resolve_preprocessed_dataset(
        dataset_root=args.dataset,
        cfg=cfg,
        device=args.device,
    )

    # Data
    train_loader, val_loader, test_loader, class_weights = build_dataloaders(
        dataset_root=dataset_root,
        cfg=cfg,
        seed=args.seed,
    )

    # Model
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model parameters: {n_params:.1f}M")

    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=cfg,
        class_weights=class_weights,
        device=device,
        test_loader=test_loader,
        test_every=args.test_every,
    )
    trainer.train()

    if args.skip_test:
        print("\nSkipping held-out test evaluation (--skip-test).")
        return

    # Final evaluation on held-out test set
    print("\n=== Final Test Set Evaluation ===")
    from evaluation import Evaluator

    evaluator = Evaluator(cfg, device)
    test_metrics = evaluator.evaluate(model, test_loader, split="test")

    print("\nTest metrics:")
    for k, v in sorted(test_metrics.items()):
        print(f"  {k}: {v:.4f}")


if __name__ == "__main__":
    main()
