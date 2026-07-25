"""Shared unequal temporal sampling helpers for training and inference."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import Literal, Sequence, TypeVar


SamplingMode = Literal["train", "eval"]
T = TypeVar("T")

PARTITIONED_SEGMENTS: tuple[tuple[float, float, int], ...] = (
    (0.00, 0.37, 2),
    (0.37, 0.94, 17),
    (0.94, 1.00, 1),
)
PARTITIONED_NUM_FRAMES = sum(num_bins for _, _, num_bins in PARTITIONED_SEGMENTS)


def validate_partitioned_num_frames(num_frames: int) -> int:
    """Ensure config and sampler stay aligned on the fixed frame contract."""
    value = int(num_frames)
    if value != PARTITIONED_NUM_FRAMES:
        raise ValueError(
            "This project now expects data.num_frames="
            f"{PARTITIONED_NUM_FRAMES}, got {value}."
        )
    return value


def sample_partitioned_indices(num_frames_total: int, mode: SamplingMode) -> list[int]:
    """
    Sample frame indices using the fixed unequal temporal partition.

    Train mode picks one random frame per bin.
    Eval mode picks the deterministic bin center.
    """
    n = int(num_frames_total)
    if n <= 0:
        raise ValueError("Cannot sample frames from an empty clip.")
    if mode not in {"train", "eval"}:
        raise ValueError(f"Unsupported sampling mode: {mode}")

    last_valid = n - 1
    indices: list[int] = []

    for seg_start, seg_end, num_bins in PARTITIONED_SEGMENTS:
        seg_width = seg_end - seg_start
        for bin_idx in range(num_bins):
            bin_start_frac = seg_start + seg_width * (bin_idx / num_bins)
            bin_end_frac = seg_start + seg_width * ((bin_idx + 1) / num_bins)

            lo = math.floor(n * bin_start_frac)
            hi = math.floor(n * bin_end_frac)

            if lo >= n:
                lo = last_valid
            else:
                lo = max(lo, 0)

            if hi <= lo:
                hi = min(n, lo + 1)
            else:
                hi = min(hi, n)

            if hi <= lo:
                hi = min(n, lo + 1)

            if mode == "train":
                idx = random.randint(lo, hi - 1)
            else:
                idx = lo + (hi - lo - 1) // 2

            indices.append(min(max(idx, 0), last_valid))

    return sorted(indices)


def sample_partitioned_items(items: Sequence[T], mode: SamplingMode) -> list[T]:
    """Return sampled items using the shared unequal-bin index helper."""
    indices = sample_partitioned_indices(len(items), mode=mode)
    return [items[idx] for idx in indices]


def sample_partitioned_paths(frame_paths: Sequence[Path], mode: SamplingMode) -> list[Path]:
    """Path-specific wrapper used by the dataset loader."""
    return sample_partitioned_items(frame_paths, mode=mode)
