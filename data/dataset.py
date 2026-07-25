"""
FencingDataset loads clips of frames and their binary point labels.

Expected on-disk layout:
    dataset_root/
        person_a/
            clip_001/
                frame_000.jpg
                frame_001.jpg
                ...
        person_b/
            clip_001/
                ...

Each sub-directory under a class folder is one clip. Frames inside a clip are
sorted lexicographically, then sampled with the shared unequal 20-frame scheme:
2 frames from the first 37 percent, 17 from 37-94 percent, and 1 from the
last 6 percent.
"""

import math
import random
from pathlib import Path
from typing import Dict, Iterator, List, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset, Sampler, WeightedRandomSampler

from .augmentations import build_transforms
from .sampling import (
    PARTITIONED_NUM_FRAMES,
    SamplingMode,
    sample_partitioned_paths,
    validate_partitioned_num_frames,
)

# Label mapping must match configs/default.yaml class_names order.
CLASS_TO_IDX: Dict[str, int] = {
    "person_a": 0,
    "person_b": 1,
}
IDX_TO_CLASS: Dict[int, str] = {v: k for k, v in CLASS_TO_IDX.items()}


class FencingDataset(Dataset):
    """
    Args:
        samples: list of (clip_dir_path, label_int) tuples
        transform: callable that takes List[PIL.Image] -> Tensor (T, C, H, W)
        num_frames: must stay aligned with the shared frame sampler
        sampling_mode: "train" samples randomly within each bin, "eval" is deterministic
    """

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        transform,
        num_frames: int = PARTITIONED_NUM_FRAMES,
        sampling_mode: SamplingMode = "eval",
        horizontal_flip_label_swap: bool = False,
        horizontal_flip_label_swap_prob: float = 0.0,
        sampling_segments: list[list[float | int]] | None = None,
    ):
        self.samples = samples
        self.transform = transform
        self.sampling_segments = sampling_segments
        self.num_frames = validate_partitioned_num_frames(num_frames, sampling_segments)
        self.sampling_mode = sampling_mode
        if horizontal_flip_label_swap and len(CLASS_TO_IDX) != 2:
            raise ValueError("Label-swapped horizontal flips require exactly two classes.")
        if not 0.0 <= horizontal_flip_label_swap_prob <= 1.0:
            raise ValueError("horizontal_flip_label_swap_prob must be between 0.0 and 1.0.")
        self.horizontal_flip_label_swap = horizontal_flip_label_swap
        self.horizontal_flip_label_swap_prob = horizontal_flip_label_swap_prob

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        clip_dir, label = self.samples[idx]
        do_flip = (
            self.sampling_mode == "train"
            and self.horizontal_flip_label_swap
            and random.random() < self.horizontal_flip_label_swap_prob
        )
        if do_flip:
            label = 1 - label
        frame_paths = self._get_frame_paths(clip_dir)
        sampled_paths = self._sample_frames(frame_paths)
        images = []
        for path in sampled_paths:
            with Image.open(path) as image:
                frame = image.convert("RGB")
                if do_flip:
                    frame = ImageOps.mirror(frame)
                images.append(frame)
        clip_tensor = self.transform(images)  # (T, C, H, W)
        return clip_tensor, label

    def _get_frame_paths(self, clip_dir: Path) -> List[Path]:
        exts = {".jpg", ".jpeg", ".png"}
        paths = sorted(
            p for p in clip_dir.iterdir()
            if p.suffix.lower() in exts
        )
        if not paths:
            raise RuntimeError(f"No frames found in {clip_dir}")
        return paths

    def _sample_frames(self, frame_paths: List[Path]) -> List[Path]:
        sampled = sample_partitioned_paths(
            frame_paths,
            mode=self.sampling_mode,
            segments=self.sampling_segments,
        )
        if len(sampled) != self.num_frames:
            raise RuntimeError(
                f"Expected {self.num_frames} sampled frames, got {len(sampled)}."
            )
        return sampled


class BalancedBatchSampler(Sampler[List[int]]):
    """Yield batches with one example from each class to reduce class collapse."""

    def __init__(
        self,
        samples: List[Tuple[Path, int]],
        num_classes: int,
        seed: int = 42,
    ):
        self.num_classes = num_classes
        self.seed = seed
        self.epoch = 0
        self.indices_by_class: Dict[int, List[int]] = {
            class_idx: [] for class_idx in range(num_classes)
        }
        for idx, (_, label) in enumerate(samples):
            self.indices_by_class[label].append(idx)

        missing = [
            IDX_TO_CLASS.get(class_idx, str(class_idx))
            for class_idx, indices in self.indices_by_class.items()
            if not indices
        ]
        if missing:
            raise RuntimeError(
                "Balanced batches require at least one training sample per class; "
                f"missing: {', '.join(missing)}"
            )

        self.num_batches = max(len(indices) for indices in self.indices_by_class.values())

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        shuffled_by_class = {}
        for class_idx, indices in self.indices_by_class.items():
            shuffled = indices[:]
            rng.shuffle(shuffled)
            repeats = math.ceil(self.num_batches / len(shuffled))
            shuffled_by_class[class_idx] = (shuffled * repeats)[:self.num_batches]

        class_order = list(range(self.num_classes))
        for batch_idx in range(self.num_batches):
            rng.shuffle(class_order)
            yield [shuffled_by_class[class_idx][batch_idx] for class_idx in class_order]

        self.epoch += 1

    def __len__(self) -> int:
        return self.num_batches


def _discover_clips(dataset_root: Path) -> List[Tuple[Path, int]]:
    """Walk dataset_root and collect (clip_dir, label) pairs."""
    samples = []
    for class_name, label in CLASS_TO_IDX.items():
        class_dir = dataset_root / class_name
        if not class_dir.exists():
            continue
        for clip_dir in sorted(class_dir.iterdir()):
            if clip_dir.is_dir():
                samples.append((clip_dir, label))
    if not samples:
        raise RuntimeError(
            f"No clips found under {dataset_root}. "
            "Expected sub-directories: person_a/, person_b/"
        )
    return samples


def _split_samples(
    samples: List[Tuple[Path, int]],
    train_ratio: float,
    val_ratio: float,
    seed: int = 42,
) -> Tuple[List, List, List]:
    """Stratified split that keeps class balance across splits."""
    rng = random.Random(seed)

    by_class: Dict[int, List] = {}
    for sample in samples:
        by_class.setdefault(sample[1], []).append(sample)

    train, val, test = [], [], []
    for class_samples in by_class.values():
        shuffled = class_samples[:]
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = max(1, int(n * train_ratio))
        n_val = max(1, int(n * val_ratio))
        train.extend(shuffled[:n_train])
        val.extend(shuffled[n_train:n_train + n_val])
        test.extend(shuffled[n_train + n_val:])

    return train, val, test


def _compute_class_weights(
    samples: List[Tuple[Path, int]],
    num_classes: int,
) -> torch.Tensor:
    """Inverse-frequency class weights for imbalanced datasets."""
    counts = np.zeros(num_classes, dtype=float)
    for _, label in samples:
        counts[label] += 1
    counts = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    weights /= weights.sum()
    return torch.tensor(weights, dtype=torch.float32)


def build_dataloaders(
    dataset_root: str,
    cfg: dict,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor | None]:
    """
    Build train, val, and test DataLoaders from a dataset root directory.

    Returns:
        train_loader, val_loader, test_loader, class_weights_or_none
    """
    root = Path(dataset_root)
    samples = _discover_clips(root)

    train_ratio = cfg["data"]["train_split"]
    val_ratio = cfg["data"]["val_split"]

    train_samples, val_samples, test_samples = _split_samples(
        samples, train_ratio, val_ratio, seed=seed
    )

    train_loader, val_loader, test_loader, loss_weights = build_dataloaders_from_samples(
        train_samples=train_samples,
        val_samples=val_samples,
        test_samples=test_samples,
        cfg=cfg,
        seed=seed,
    )

    train_count = len(train_loader.dataset)
    flip_note = ""
    if cfg["data"].get("horizontal_flip_label_swap", False):
        flip_prob = float(cfg["data"].get("horizontal_flip_label_swap_prob", 0.5))
        expected_flips = len(train_samples) * flip_prob
        flip_note = (
            f" ({len(train_samples)} original, random label-swapped "
            f"flip p={flip_prob:.2f}, ~{expected_flips:.1f} flipped views/epoch)"
        )
    print(
        f"Dataset split - train: {train_count}{flip_note}, "
        f"val: {len(val_samples)}, test: {len(test_samples)} clips"
    )
    return train_loader, val_loader, test_loader, loss_weights


def build_dataloaders_from_samples(
    train_samples: List[Tuple[Path, int]],
    val_samples: List[Tuple[Path, int]],
    test_samples: List[Tuple[Path, int]] | None,
    cfg: dict,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader | None, torch.Tensor | None]:
    """Build DataLoaders from precomputed clip-level sample splits."""
    sampling_segments = cfg["data"].get("sampling_segments")
    num_frames = validate_partitioned_num_frames(
        cfg["data"]["num_frames"],
        sampling_segments,
    )
    num_classes = cfg["model"]["num_classes"]
    batch_size = cfg["training"]["batch_size"]
    num_workers = cfg["training"]["num_workers"]
    use_label_swapped_flips = cfg["data"].get("horizontal_flip_label_swap", False)
    flip_prob = float(cfg["data"].get("horizontal_flip_label_swap_prob", 0.5))
    if use_label_swapped_flips and num_classes != 2:
        raise ValueError("Label-swapped horizontal flips require exactly two classes.")
    effective_train_samples = train_samples

    train_ds = FencingDataset(
        effective_train_samples,
        transform=build_transforms(cfg, "train"),
        num_frames=num_frames,
        sampling_mode="train",
        horizontal_flip_label_swap=use_label_swapped_flips,
        horizontal_flip_label_swap_prob=flip_prob if use_label_swapped_flips else 0.0,
        sampling_segments=sampling_segments,
    )
    val_ds = FencingDataset(
        val_samples,
        transform=build_transforms(cfg, "val"),
        num_frames=num_frames,
        sampling_mode="eval",
        sampling_segments=sampling_segments,
    )
    test_ds = None
    if test_samples is not None:
        test_ds = FencingDataset(
            test_samples,
            transform=build_transforms(cfg, "test"),
            num_frames=num_frames,
            sampling_mode="eval",
            sampling_segments=sampling_segments,
        )

    # The current person_a/person_b dataset is only mildly imbalanced. Applying
    # both weighted sampling and weighted loss can over-correct and push the
    # model into one-class predictions, so imbalance handling is opt-in.
    class_weights = _compute_class_weights(effective_train_samples, num_classes)
    use_weighted_sampler = cfg["training"].get("use_weighted_sampler", False)
    use_class_weights = cfg["training"].get("use_class_weights", False)
    use_balanced_batches = cfg["training"].get("use_balanced_batches", False)

    if use_balanced_batches and batch_size != num_classes:
        raise ValueError(
            "use_balanced_batches expects batch_size to equal num_classes "
            f"({num_classes}) so each batch has one sample per class."
        )
    if use_balanced_batches and use_weighted_sampler:
        raise ValueError("use_balanced_batches and use_weighted_sampler cannot both be enabled.")

    sampler = None
    batch_sampler = None
    if use_weighted_sampler:
        sample_weights = torch.tensor(
            [class_weights[label].item() for _, label in effective_train_samples]
        )
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(effective_train_samples),
            replacement=True,
        )
    elif use_balanced_batches:
        batch_sampler = BalancedBatchSampler(
            effective_train_samples,
            num_classes=num_classes,
            seed=seed,
        )

    # pin_memory only benefits CUDA; on MPS/CPU it can silently drop batches.
    pin = torch.cuda.is_available()

    if batch_sampler is not None:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=pin,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            shuffle=sampler is None,
            num_workers=num_workers,
            pin_memory=pin,
            drop_last=True,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin,
    )
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin,
        )

    loss_weights = class_weights if use_class_weights else None
    return train_loader, val_loader, test_loader, loss_weights
