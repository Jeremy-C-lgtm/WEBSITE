"""Time a few training steps for a config without running a full epoch."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data import build_dataloaders
from models import build_model
from training.losses import build_loss


def main():
    parser = argparse.ArgumentParser(description="Probe training step timing.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device)
    print("torch:", torch.__version__, flush=True)
    print("device:", device, flush=True)
    if device.type == "cuda":
        print("device_name:", torch.cuda.get_device_name(0), flush=True)

    t0 = time.perf_counter()
    train_loader, _, _, class_weights = build_dataloaders(args.dataset, cfg, seed=args.seed)
    print("dataloaders_seconds:", round(time.perf_counter() - t0, 2), flush=True)
    print("steps_per_epoch:", len(train_loader), flush=True)

    model = build_model(cfg).to(device)
    criterion = build_loss(cfg, class_weights.to(device) if class_weights is not None else None)
    optimizer_name = cfg["training"].get("optimizer", "adamw").lower()
    optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    optimizer = optimizer_cls(model.parameters(), lr=cfg["training"]["learning_rate"])
    use_amp = cfg["training"].get("mixed_precision", False) and device.type == "cuda"

    model.train()
    timings = []
    for step_idx, batch in enumerate(train_loader, start=1):
        if step_idx > args.steps:
            break
        clips, labels = batch[:2]
        clips = clips.to(device)
        labels = labels.to(device)

        step_start = time.perf_counter()
        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(clips)
            loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - step_start
        timings.append(elapsed)
        print(f"step={step_idx} seconds={elapsed:.2f} loss={float(loss.detach().cpu()):.4f}", flush=True)

    if timings:
        avg = sum(timings) / len(timings)
        print("avg_step_seconds:", round(avg, 2), flush=True)
        print("estimated_epoch_seconds:", round(avg * len(train_loader), 2), flush=True)
        print("estimated_20_epoch_hours:", round(avg * len(train_loader) * 20 / 3600, 2), flush=True)


if __name__ == "__main__":
    main()
