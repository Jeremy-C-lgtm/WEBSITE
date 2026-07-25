"""Build a darkened dataset using one stable two-fencer mask per clip."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from tqdm import tqdm

from build_darkened_dataset import (
    IMAGE_EXTENSIONS,
    darken_background,
    resolve_device,
    save_image,
    select_fencer_boxes,
)


def union_boxes(
    pairs: list[list[tuple[int, int, int, int]]],
) -> list[tuple[int, int, int, int]]:
    if not pairs:
        return []

    left_boxes = [pair[0] for pair in pairs]
    right_boxes = [pair[1] for pair in pairs]

    def union(items):
        return (
            min(box[0] for box in items),
            min(box[1] for box in items),
            max(box[2] for box in items),
            max(box[3] for box in items),
        )

    return [union(left_boxes), union(right_boxes)]


def detect_anchor_pairs(
    model,
    frame_paths: list[Path],
    device: torch.device,
    stride: int,
    batch_size: int,
    score_threshold: float,
    fallback_score_threshold: float,
) -> tuple[list[list[tuple[int, int, int, int]]], int]:
    anchor_indices = list(range(0, len(frame_paths), stride))
    if anchor_indices[-1] != len(frame_paths) - 1:
        anchor_indices.append(len(frame_paths) - 1)

    pairs = []
    detector_frames = 0
    for start in range(0, len(anchor_indices), batch_size):
        indices = anchor_indices[start:start + batch_size]
        tensors = []
        for index in indices:
            with Image.open(frame_paths[index]) as raw:
                tensors.append(TF.to_tensor(raw.convert("RGB")).to(device))

        with torch.inference_mode():
            predictions = model(tensors)
        detector_frames += len(tensors)

        for prediction in predictions:
            boxes = select_fencer_boxes(
                prediction,
                score_threshold,
                fallback_score_threshold,
            )
            if len(boxes) >= 2:
                pairs.append(boxes)

    return pairs, detector_frames


def main():
    parser = argparse.ArgumentParser(
        description="Darken backgrounds using a stable whole-clip two-fencer mask."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--detection-stride", type=int, default=15)
    parser.add_argument("--score-threshold", type=float, default=0.45)
    parser.add_argument("--fallback-score-threshold", type=float, default=0.15)
    parser.add_argument("--background-factor", type=float, default=0.35)
    parser.add_argument("--padding-fraction", type=float, default=0.28)
    parser.add_argument("--feather-radius", type=float, default=8.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must be outside the source dataset.")
    if args.detection_stride < 1 or args.batch_size < 1:
        raise ValueError("Stride and batch size must be at least 1.")

    image_paths = sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    clips: dict[Path, list[Path]] = {}
    for path in image_paths:
        clips.setdefault(path.parent, []).append(path)

    device = resolve_device(args.device)
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()

    print(f"source: {source}")
    print(f"output: {output}")
    print(f"device: {device}")
    print(f"clips_total: {len(clips)}")
    print(f"images_total: {len(image_paths)}")

    clips_with_pair = 0
    clips_unchanged = 0
    frames_darkened = 0
    frames_unchanged = 0
    detector_frames = 0
    started = time.time()

    for clip_dir, frame_paths in tqdm(clips.items(), desc="clips"):
        output_clip = output / clip_dir.relative_to(source)
        pending = [
            path for path in frame_paths
            if args.overwrite or not (output_clip / path.name).exists()
        ]
        if not pending:
            continue

        pairs, clip_detector_frames = detect_anchor_pairs(
            model,
            frame_paths,
            device=device,
            stride=args.detection_stride,
            batch_size=args.batch_size,
            score_threshold=args.score_threshold,
            fallback_score_threshold=args.fallback_score_threshold,
        )
        detector_frames += clip_detector_frames
        boxes = union_boxes(pairs)

        if len(boxes) >= 2:
            clips_with_pair += 1
        else:
            clips_unchanged += 1

        for source_path in pending:
            with Image.open(source_path) as raw:
                image = raw.convert("RGB")
            if len(boxes) >= 2:
                image = darken_background(
                    image,
                    boxes,
                    background_factor=args.background_factor,
                    padding_fraction=args.padding_fraction,
                    feather_radius=args.feather_radius,
                )
                frames_darkened += 1
            else:
                frames_unchanged += 1
            save_image(image, output_clip / source_path.name)

    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() in IMAGE_EXTENSIONS:
            continue
        destination = output / path.relative_to(source)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

    manifest = {
        "source": str(source),
        "output": str(output),
        "clips_total": len(clips),
        "images_total": len(image_paths),
        "clips_with_two_fencer_union": clips_with_pair,
        "clips_left_unchanged": clips_unchanged,
        "frames_darkened": frames_darkened,
        "frames_unchanged": frames_unchanged,
        "detector_frames": detector_frames,
        "detection_stride": args.detection_stride,
        "score_threshold": args.score_threshold,
        "fallback_score_threshold": args.fallback_score_threshold,
        "background_factor": args.background_factor,
        "padding_fraction": args.padding_fraction,
        "feather_radius": args.feather_radius,
        "elapsed_seconds": time.time() - started,
        "mask_mode": "whole_clip_union",
        "one_fencer_masks_possible": False,
        "reversible": True,
        "rollback": f"Use the original dataset path: {source}",
    }
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "darkening_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
