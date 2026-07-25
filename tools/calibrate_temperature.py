"""Fit softmax temperature on the validation split for a saved checkpoint."""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders
from models import build_model
from utils.checkpoint import CheckpointManager


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


@torch.no_grad()
def collect_logits(model, loader, device: torch.device):
    logits = []
    labels = []
    model.eval().to(device)
    for batch in loader:
        clips, y = batch[:2]
        frame_mask = batch[2] if len(batch) == 3 else None
        clips = clips.to(device)
        if frame_mask is not None:
            frame_mask = frame_mask.to(device)
        logits.append(model(clips, frame_mask=frame_mask).detach().cpu())
        labels.append(y.detach().cpu())
    return torch.cat(logits, dim=0), torch.cat(labels, dim=0)


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, max_iter: int) -> float:
    log_temperature = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp()
        loss = F.cross_entropy(logits / temperature, labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(min=1e-6).item())


def main():
    parser = argparse.ArgumentParser(description="Calibrate checkpoint softmax temperature.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument(
        "--write-config",
        default=None,
        help="Optional output YAML path with inference.temperature set.",
    )
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = resolve_device(args.device)
    _, val_loader, _, _ = build_dataloaders(args.dataset, cfg, seed=args.seed)

    model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["pretrained"] = False
    model = build_model(model_cfg)
    checkpoint = CheckpointManager.load(args.checkpoint, device="cpu")
    model.load_state_dict(checkpoint["model_state_dict"])

    logits, labels = collect_logits(model, val_loader, device)
    before = F.cross_entropy(logits, labels).item()
    temperature = fit_temperature(logits, labels, args.max_iter)
    after = F.cross_entropy(logits / temperature, labels).item()

    print(f"checkpoint_epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"temperature: {temperature:.6f}")
    print(f"val_nll_before: {before:.6f}")
    print(f"val_nll_after: {after:.6f}")

    if args.write_config:
        out_cfg = copy.deepcopy(cfg)
        out_cfg.setdefault("inference", {})["temperature"] = temperature
        out_path = Path(args.write_config)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(out_cfg, f, sort_keys=False)
        print(f"wrote_config: {out_path}")


if __name__ == "__main__":
    main()
