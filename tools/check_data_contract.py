"""Check lightweight dataset invariants without opening frame/video files."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import (
    IDX_TO_CLASS,
    _discover_clips,
    _split_samples,
)


def summarize(samples):
    counts = Counter(label for _, label in samples)
    return {
        IDX_TO_CLASS.get(label, str(label)): counts[label]
        for label in sorted(counts)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset split/flip contract.")
    parser.add_argument("--dataset", default="training data")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    samples = _discover_clips(Path(args.dataset))
    train, val, test = _split_samples(
        samples,
        cfg["data"]["train_split"],
        cfg["data"]["val_split"],
        seed=args.seed,
    )
    train_set = {path for path, _ in train}
    val_set = {path for path, _ in val}
    test_set = {path for path, _ in test}
    overlap = {
        "train_val": sorted(path.as_posix() for path in train_set & val_set),
        "train_test": sorted(path.as_posix() for path in train_set & test_set),
        "val_test": sorted(path.as_posix() for path in val_set & test_set),
    }
    leaked = sum(len(paths) for paths in overlap.values())

    flip_enabled = cfg["data"].get("horizontal_flip_label_swap", False)
    flip_prob = float(cfg["data"].get("horizontal_flip_label_swap_prob", 0.5))
    effective_train_len = len(train)
    expected_flipped_views = len(train) * flip_prob if flip_enabled else 0.0
    flip_errors = []
    if flip_enabled and cfg["model"]["num_classes"] != 2:
        flip_errors.append("label-swapped flips require exactly two classes")
    if not 0.0 <= flip_prob <= 1.0:
        flip_errors.append("horizontal_flip_label_swap_prob must be between 0.0 and 1.0")

    print(f"dataset: {args.dataset}")
    print(f"config: {args.config}")
    print(f"original clips: {len(samples)} {summarize(samples)}")
    print(f"split train: {len(train)} {summarize(train)}")
    print(f"split val: {len(val)} {summarize(val)}")
    print(f"split test: {len(test)} {summarize(test)}")
    print(f"effective train dataset length: {effective_train_len} {summarize(train)}")
    print(f"random label-swapped flip enabled: {flip_enabled}")
    print(f"random label-swapped flip probability: {flip_prob:.2f}")
    print(f"expected flipped train views per epoch: about {expected_flipped_views:.1f}")
    print("val/test flipped views: 0")
    print(f"split overlap paths: {leaked}")
    print(f"flip config errors: {len(flip_errors)}")

    if leaked:
        raise SystemExit(f"Split overlap detected: {overlap}")
    if flip_errors:
        raise SystemExit(f"Flip config contract failed: {flip_errors[:10]}")
    print("data contract ok")


if __name__ == "__main__":
    main()
