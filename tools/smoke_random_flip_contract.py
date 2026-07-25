"""Smoke-check random label-swapped horizontal flip dataset behavior."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.dataset import CLASS_TO_IDX, FencingDataset
from data.sampling import PARTITIONED_NUM_FRAMES


def _write_clip(clip_dir: Path) -> None:
    clip_dir.mkdir(parents=True)
    for frame_idx in range(PARTITIONED_NUM_FRAMES):
        image = Image.new("RGB", (8, 8), (frame_idx, 0, 255 - frame_idx))
        image.save(clip_dir / f"frame_{frame_idx:03d}.jpg")


def _dummy_transform(frames):
    return torch.zeros((len(frames), 3, 8, 8), dtype=torch.float32)


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        person_a_clip = root / "person_a" / "clip_001"
        person_b_clip = root / "person_b" / "clip_001"
        _write_clip(person_a_clip)
        _write_clip(person_b_clip)

        samples = [
            (person_a_clip, CLASS_TO_IDX["person_a"]),
            (person_b_clip, CLASS_TO_IDX["person_b"]),
        ]

        train_ds = FencingDataset(
            samples,
            transform=_dummy_transform,
            sampling_mode="train",
            horizontal_flip_label_swap=True,
            horizontal_flip_label_swap_prob=1.0,
        )
        if len(train_ds) != len(samples):
            raise SystemExit("random flips must not expand the training dataset")

        _, flipped_a = train_ds[0]
        _, flipped_b = train_ds[1]
        if flipped_a != CLASS_TO_IDX["person_b"]:
            raise SystemExit("flipped person_a sample did not return person_b label")
        if flipped_b != CLASS_TO_IDX["person_a"]:
            raise SystemExit("flipped person_b sample did not return person_a label")

        eval_ds = FencingDataset(
            samples,
            transform=_dummy_transform,
            sampling_mode="eval",
            horizontal_flip_label_swap=True,
            horizontal_flip_label_swap_prob=1.0,
        )
        _, eval_a = eval_ds[0]
        _, eval_b = eval_ds[1]
        if eval_a != CLASS_TO_IDX["person_a"] or eval_b != CLASS_TO_IDX["person_b"]:
            raise SystemExit("eval dataset should never flip labels")

    print("random flip contract ok")


if __name__ == "__main__":
    main()
