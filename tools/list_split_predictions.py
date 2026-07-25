"""List per-clip predictions for a saved checkpoint."""

import argparse
import copy
import random
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.augmentations import build_transforms
from data.dataset import CLASS_TO_IDX, FencingDataset
from models import build_model
from utils.checkpoint import CheckpointManager


def split_samples(dataset_root: Path, train_ratio: float, val_ratio: float, seed: int):
    samples = []
    for class_name, label in CLASS_TO_IDX.items():
        for clip_dir in sorted((dataset_root / class_name).iterdir()):
            if clip_dir.is_dir():
                samples.append((clip_dir, label))

    by_class = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    rng = random.Random(seed)
    splits = {"train": [], "val": [], "test": []}
    for class_samples in by_class.values():
        shuffled = class_samples[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        splits["train"].extend(shuffled[:n_train])
        splits["val"].extend(shuffled[n_train:n_train + n_val])
        splits["test"].extend(shuffled[n_train + n_val:])
    return splits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    temperature = cfg.get("inference", {}).get("temperature", 1.0)
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    dataset_root = Path(args.dataset)
    splits = split_samples(
        dataset_root,
        cfg["data"]["train_split"],
        cfg["data"]["val_split"],
        args.seed,
    )
    samples = splits[args.split]
    ds = FencingDataset(
        samples,
        transform=build_transforms(cfg, "val"),
        num_frames=cfg["data"]["num_frames"],
        sampling_mode="eval",
    )

    device = torch.device(args.device)
    ckpt = CheckpointManager.load(args.checkpoint, device=device)
    model_cfg = copy.deepcopy(cfg)
    model_cfg["model"]["pretrained"] = False
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()

    names = cfg["class_names"]
    rows = []
    with torch.no_grad():
        for i, (clip_dir, label) in enumerate(samples):
            clip, _ = ds[i]
            logits = model(clip.unsqueeze(0).to(device))
            probs = torch.softmax((logits / temperature).cpu(), dim=1)[0]
            pred = int(probs.argmax().item())
            rows.append((pred == label, clip_dir, names[label], names[pred], probs[pred].item()))

    for ok, clip_dir, true_name, pred_name, confidence in rows:
        status = "OK" if ok else "MISS"
        rel = clip_dir.relative_to(dataset_root).as_posix()
        print(f"{status}\t{rel}\ttrue={true_name}\tpred={pred_name}\tconf={confidence:.3f}")


if __name__ == "__main__":
    main()
