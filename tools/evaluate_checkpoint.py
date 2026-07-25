"""Evaluate a saved checkpoint and write split-specific metrics/plots."""

import argparse
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders
from evaluation import Evaluator
from models import build_model
from utils.checkpoint import CheckpointManager


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved checkpoint.")
    parser.add_argument("--dataset", required=True, help="Path to dataset root directory")
    parser.add_argument("--config", required=True, help="Config YAML path")
    parser.add_argument("--checkpoint", required=True, help="Checkpoint .pt path")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--device", default="auto", help="Device: auto | cpu | cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--tag",
        default="best",
        help="Suffix tag for generated confusion matrix, e.g. best.",
    )
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    _, val_loader, test_loader, _ = build_dataloaders(
        dataset_root=args.dataset,
        cfg=cfg,
        seed=args.seed,
    )
    loader = val_loader if args.split == "val" else test_loader

    checkpoint = CheckpointManager.load(args.checkpoint, device=device)
    model = build_model(cfg)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics = Evaluator(cfg, device).evaluate(
        model,
        loader,
        split=args.split,
        epoch=args.tag,
    )

    print(f"\nCheckpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    for key, value in sorted(metrics.items()):
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
