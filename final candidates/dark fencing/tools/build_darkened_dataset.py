"""Build a reversible background-darkened copy of a frame dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageFilter
from torchvision.models.detection import (
    SSDLite320_MobileNet_V3_Large_Weights,
    ssdlite320_mobilenet_v3_large,
)
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
PERSON_CLASS_ID = 1


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def select_fencer_boxes(
    prediction: dict[str, torch.Tensor],
    score_threshold: float,
    fallback_score_threshold: float,
) -> list[tuple[int, int, int, int]]:
    boxes = prediction["boxes"].detach().cpu()
    labels = prediction["labels"].detach().cpu()
    scores = prediction["scores"].detach().cpu()

    people = []
    for box, label, score in zip(boxes, labels, scores):
        score_value = float(score)
        if int(label) != PERSON_CLASS_ID or score_value < fallback_score_threshold:
            continue
        x1, y1, x2, y2 = box.tolist()
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        people.append(
            (
                area,
                score_value,
                (round(x1), round(y1), round(x2), round(y2)),
            )
        )

    people.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if len(people) < 2 or max(item[1] for item in people[:2]) < score_threshold:
        return []
    chosen = [item[2] for item in people[:2]]
    return sorted(chosen, key=lambda box: box[0])


def expand_box(
    box: tuple[int, int, int, int],
    width: int,
    height: int,
    padding_fraction: float,
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    pad_x = round((x2 - x1) * padding_fraction)
    pad_y = round((y2 - y1) * padding_fraction)
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def build_foreground_mask(
    size: tuple[int, int],
    boxes: list[tuple[int, int, int, int]],
    padding_fraction: float,
    feather_radius: float,
) -> Image.Image:
    width, height = size
    mask = np.zeros((height, width), dtype=np.uint8)
    expanded = [
        expand_box(box, width, height, padding_fraction)
        for box in boxes
    ]

    for x1, y1, x2, y2 in expanded:
        mask[y1:y2, x1:x2] = 255

    if len(expanded) >= 2:
        left, right = expanded[0], expanded[1]
        x1 = min(left[0], right[0])
        x2 = max(left[2], right[2])
        y1 = min(left[1], right[1])
        y2 = max(left[3], right[3])
        mask[y1:y2, x1:x2] = 255

    foreground = Image.fromarray(mask, mode="L")
    if feather_radius > 0:
        foreground = foreground.filter(ImageFilter.GaussianBlur(feather_radius))
    return foreground


def darken_background(
    image: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    background_factor: float,
    padding_fraction: float,
    feather_radius: float,
) -> Image.Image:
    if len(boxes) < 2:
        return image.copy()

    foreground_mask = build_foreground_mask(
        image.size,
        boxes,
        padding_fraction=padding_fraction,
        feather_radius=feather_radius,
    )
    darkened = TF.adjust_brightness(image, background_factor)
    return Image.composite(image, darkened, foreground_mask)


def save_image(image: Image.Image, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        image.save(output_path, quality=95, subsampling=0)
    else:
        image.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Create a separate dataset with detected background darkened."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--score-threshold", type=float, default=0.45)
    parser.add_argument("--fallback-score-threshold", type=float, default=0.15)
    parser.add_argument(
        "--detection-stride",
        type=int,
        default=15,
        help="Run person detection every N frames per clip and reuse the last valid pair.",
    )
    parser.add_argument("--background-factor", type=float, default=0.35)
    parser.add_argument("--padding-fraction", type=float, default=0.18)
    parser.add_argument("--feather-radius", type=float, default=8.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 < args.background_factor <= 1:
        raise ValueError("--background-factor must be in (0, 1].")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.detection_stride < 1:
        raise ValueError("--detection-stride must be at least 1.")

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must be outside the source dataset.")

    image_paths = sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if args.limit is not None:
        image_paths = image_paths[: args.limit]

    pending = []
    for source_path in image_paths:
        output_path = output / source_path.relative_to(source)
        if args.overwrite or not output_path.exists():
            pending.append(source_path)

    device = resolve_device(args.device)
    weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    model = ssdlite320_mobilenet_v3_large(weights=weights).to(device).eval()

    print(f"source: {source}")
    print(f"output: {output}")
    print(f"device: {device}")
    print(f"images_total: {len(image_paths)}")
    print(f"images_pending: {len(pending)}")

    detected_two = 0
    reused_previous_pair = 0
    left_unchanged = 0
    detector_frames = 0
    cached_pair_frames = 0
    previous_boxes_by_clip: dict[Path, list[tuple[int, int, int, int]]] = {}
    frame_number_by_clip: dict[Path, int] = {}
    started = time.time()

    for start in tqdm(range(0, len(pending), args.batch_size), desc="darkening"):
        batch_paths = pending[start:start + args.batch_size]
        images = []
        for path in batch_paths:
            with Image.open(path) as raw:
                image = raw.convert("RGB")
            images.append(image)

        detection_indices = []
        detection_tensors = []
        for batch_idx, (path, image) in enumerate(zip(batch_paths, images)):
            clip_key = path.parent
            frame_number = frame_number_by_clip.get(clip_key, 0)
            frame_number_by_clip[clip_key] = frame_number + 1
            should_detect = frame_number % args.detection_stride == 0
            if should_detect:
                detection_indices.append(batch_idx)
                detection_tensors.append(TF.to_tensor(image).to(device))

        predictions_by_index = {}
        if detection_tensors:
            with torch.inference_mode():
                predictions = model(detection_tensors)
            detector_frames += len(detection_tensors)
            predictions_by_index = dict(zip(detection_indices, predictions))

        for batch_idx, (source_path, image) in enumerate(zip(batch_paths, images)):
            clip_key = source_path.parent
            prediction = predictions_by_index.get(batch_idx)
            if prediction is not None:
                boxes = select_fencer_boxes(
                    prediction,
                    args.score_threshold,
                    args.fallback_score_threshold,
                )
                if len(boxes) >= 2:
                    detected_two += 1
                    previous_boxes_by_clip[clip_key] = boxes
                elif clip_key in previous_boxes_by_clip:
                    boxes = previous_boxes_by_clip[clip_key]
                    reused_previous_pair += 1
                else:
                    boxes = []
                    left_unchanged += 1
            elif clip_key in previous_boxes_by_clip:
                boxes = previous_boxes_by_clip[clip_key]
                cached_pair_frames += 1
            else:
                boxes = []
                left_unchanged += 1

            processed = darken_background(
                image,
                boxes,
                background_factor=args.background_factor,
                padding_fraction=args.padding_fraction,
                feather_radius=args.feather_radius,
            )
            save_image(processed, output / source_path.relative_to(source))

    manifest = {
        "source": str(source),
        "output": str(output),
        "images_total": len(image_paths),
        "images_processed": len(pending),
        "detected_two_or_more": detected_two,
        "reused_previous_pair": reused_previous_pair,
        "cached_pair_frames": cached_pair_frames,
        "left_unchanged_no_pair": left_unchanged,
        "detector_frames": detector_frames,
        "detection_stride": args.detection_stride,
        "score_threshold": args.score_threshold,
        "fallback_score_threshold": args.fallback_score_threshold,
        "background_factor": args.background_factor,
        "padding_fraction": args.padding_fraction,
        "feather_radius": args.feather_radius,
        "elapsed_seconds": time.time() - started,
        "reversible": True,
        "rollback": f"Use the original dataset path: {source}",
    }
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "darkening_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)

    for path in source.rglob("*"):
        if not path.is_file() or path.suffix.lower() in IMAGE_EXTENSIONS:
            continue
        destination = output / path.relative_to(source)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
