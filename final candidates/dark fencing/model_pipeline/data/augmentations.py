"""
Per-frame augmentation transforms for training and evaluation.

Training augmentations are applied consistently across all frames in a clip
to preserve temporal coherence (same spatial transform per clip).
"""

import random
from io import BytesIO
from typing import List

import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from PIL import Image, ImageFilter


def resize_with_padding(frame: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Fit the full frame into size without cropping away image content."""
    target_width, target_height = size
    src_width, src_height = frame.size
    scale = min(target_width / src_width, target_height / src_height)
    resized_width = max(1, round(src_width * scale))
    resized_height = max(1, round(src_height * scale))
    resized = frame.resize((resized_width, resized_height), Image.BILINEAR)

    canvas = Image.new("RGB", (target_width, target_height), (0, 0, 0))
    left = (target_width - resized_width) // 2
    top = (target_height - resized_height) // 2
    canvas.paste(resized, (left, top))
    return canvas


class TemporalConsistentTransform:
    """
    Wraps a set of spatial augmentations so that the same random parameters
    are applied to every frame in a clip — preventing temporal inconsistency
    that would confuse the temporal model.
    """

    def __init__(self, cfg: dict):
        self.height = cfg["data"]["frame_height"]
        self.width = cfg["data"]["frame_width"]
        # Label-swapped horizontal flips are handled by the dataset so labels
        # can be inverted with the frames. This transform never flips randomly.
        self.do_flip = False
        cj = cfg["data"]["color_jitter"]
        self.color_jitter = T.ColorJitter(
            brightness=cj["brightness"],
            contrast=cj["contrast"],
            saturation=cj["saturation"],
            hue=cj["hue"],
        )
        self.rotation_degrees = cfg["data"]["random_rotation_degrees"]
        self.erasing_prob = cfg["data"]["random_erasing_prob"]
        self.gaussian_blur_prob = cfg["data"].get("gaussian_blur_prob", 0.0)
        self.jpeg_compression_prob = cfg["data"].get("jpeg_compression_prob", 0.0)
        self.jpeg_quality = tuple(cfg["data"].get("jpeg_quality", [90, 100]))

        # Shared normalisation (ImageNet stats — used with timm backbones)
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )
        self.to_tensor = T.ToTensor()

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        """
        Args:
            frames: list of PIL Images (one per sampled frame)
        Returns:
            Tensor of shape (T, C, H, W)
        """
        # Sample clip-level random parameters once
        do_flip = self.do_flip and random.random() < 0.5
        angle = random.uniform(-self.rotation_degrees, self.rotation_degrees)
        do_blur = random.random() < self.gaussian_blur_prob
        blur_radius = random.uniform(0.1, 1.0)
        do_jpeg = random.random() < self.jpeg_compression_prob
        jpeg_quality = random.randint(int(self.jpeg_quality[0]), int(self.jpeg_quality[1]))
        # Sample ColorJitter parameters once so all frames look the same.
        # get_params returns (fn_idx, brightness, contrast, saturation, hue)
        _, brightness_f, contrast_f, saturation_f, hue_f = self.color_jitter.get_params(
            self.color_jitter.brightness,
            self.color_jitter.contrast,
            self.color_jitter.saturation,
            self.color_jitter.hue,
        )
        processed = []
        for frame in frames:
            frame = resize_with_padding(frame, (self.width, self.height))
            # Consistent flip
            if do_flip:
                frame = F.hflip(frame)
            # Consistent rotation
            frame = F.rotate(frame, angle)
            # Consistent colour jitter
            if brightness_f is not None:
                frame = F.adjust_brightness(frame, brightness_f)
            if contrast_f is not None:
                frame = F.adjust_contrast(frame, contrast_f)
            if saturation_f is not None:
                frame = F.adjust_saturation(frame, saturation_f)
            if hue_f is not None:
                frame = F.adjust_hue(frame, hue_f)
            if do_blur:
                frame = frame.filter(ImageFilter.GaussianBlur(radius=blur_radius))
            if do_jpeg:
                buffer = BytesIO()
                frame.save(buffer, format="JPEG", quality=jpeg_quality)
                buffer.seek(0)
                frame = Image.open(buffer).convert("RGB")
            # To tensor + normalise
            t = self.to_tensor(frame)
            t = self.normalize(t)
            processed.append(t)

        clip = torch.stack(processed, dim=0)  # (T, C, H, W)

        # Random erasing applied independently per frame (local occlusion)
        if self.erasing_prob > 0:
            eraser = T.RandomErasing(p=self.erasing_prob, scale=(0.02, 0.1))
            clip = torch.stack([eraser(f) for f in clip], dim=0)

        return clip


class ValTransform:
    """Deterministic resize + normalise only — no augmentation."""

    def __init__(self, cfg: dict):
        self.height = cfg["data"]["frame_height"]
        self.width = cfg["data"]["frame_width"]
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        )

    def __call__(self, frames: List[Image.Image]) -> torch.Tensor:
        processed = []
        for frame in frames:
            frame = resize_with_padding(frame, (self.width, self.height))
            processed.append(self.normalize(self.to_tensor(frame)))
        return torch.stack(processed, dim=0)


def build_transforms(cfg: dict, split: str):
    """Return the appropriate transform for a given dataset split."""
    if split == "train":
        return TemporalConsistentTransform(cfg)
    return ValTransform(cfg)
