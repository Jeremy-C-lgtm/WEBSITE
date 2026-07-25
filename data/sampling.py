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
SamplingSegments = Sequence[tuple[float, float, int]]


def normalize_sampling_segments(
    segments: Sequence[Sequence[float | int]] | None = None,
) -> list[tuple[float, float, int]]:
    """Return validated temporal sampling segments."""
    raw_segments = PARTITIONED_SEGMENTS if segments is None else segments
    normalized: list[tuple[float, float, int]] = []
    for segment in raw_segments:
        if len(segment) != 3:
            raise ValueError(f"Sampling segment must have 3 values, got {segment}.")
        start, end, bins = segment
        start = float(start)
        end = float(end)
        bins = int(bins)
        if not 0.0 <= start < end <= 1.0:
            raise ValueError(f"Invalid sampling segment bounds: {segment}.")
        if bins <= 0:
            raise ValueError(f"Sampling segment bins must be positive: {segment}.")
        normalized.append((start, end, bins))
    return normalized


def sampling_num_frames(segments: Sequence[Sequence[float | int]] | None = None) -> int:
    return sum(num_bins for _, _, num_bins in normalize_sampling_segments(segments))


def validate_partitioned_num_frames(
    num_frames: int,
    segments: Sequence[Sequence[float | int]] | None = None,
) -> int:
    """Ensure config and sampler stay aligned on the fixed frame contract."""
    value = int(num_frames)
    expected = sampling_num_frames(segments)
    if value != expected:
        raise ValueError(
            "This project now expects data.num_frames="
            f"{expected}, got {value}."
        )
    return value


def sample_partitioned_indices(
    num_frames_total: int,
    mode: SamplingMode,
    segments: Sequence[Sequence[float | int]] | None = None,
) -> list[int]:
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

    for seg_start, seg_end, num_bins in normalize_sampling_segments(segments):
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


def sample_partitioned_items(
    items: Sequence[T],
    mode: SamplingMode,
    segments: Sequence[Sequence[float | int]] | None = None,
) -> list[T]:
    """Return sampled items using the shared unequal-bin index helper."""
    indices = sample_partitioned_indices(len(items), mode=mode, segments=segments)
    return [items[idx] for idx in indices]


def sample_partitioned_paths(
    frame_paths: Sequence[Path],
    mode: SamplingMode,
    segments: Sequence[Sequence[float | int]] | None = None,
) -> list[Path]:
    """Path-specific wrapper used by the dataset loader."""
    return sample_partitioned_items(frame_paths, mode=mode, segments=segments)
