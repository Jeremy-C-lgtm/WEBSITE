"""Build a reversible copy with fixed video overlays inpainted per clip."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def detect_profile(image: np.ndarray) -> str:
    """Classify persistent overlay style from a representative RGB frame."""
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # Fencing4Everyone uses a saturated red wordmark in the top-left corner.
    top_left = hsv[: max(1, int(height * 0.14)), : max(1, int(width * 0.28))]
    red = (
        ((top_left[..., 0] <= 10) | (top_left[..., 0] >= 170))
        & (top_left[..., 1] >= 120)
        & (top_left[..., 2] >= 100)
    )
    if int(red.sum()) >= max(40, int(top_left.shape[0] * top_left.shape[1] * 0.003)):
        return "fencing4everyone"

    # Broadcast clips have a large, high-contrast lower-third graphic occupying
    # most of the bottom width. Use edge density so venue floors are not enough.
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    lower = gray[int(height * 0.76): int(height * 0.95), int(width * 0.05): int(width * 0.95)]
    edges = cv2.Canny(lower, 40, 120)
    edge_density = float((edges > 0).mean())
    dark_fraction = float((lower < 60).mean())
    if edge_density >= 0.10 or (dark_fraction >= 0.35 and float(lower.std()) >= 50):
        return "broadcast"

    return "none"


def normalized_rect(
    width: int,
    height: int,
    rect: tuple[float, float, float, float],
) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = rect
    return (
        max(0, round(width * x1)),
        max(0, round(height * y1)),
        min(width, round(width * x2)),
        min(height, round(height * y2)),
    )


def overlay_rectangles(profile: str) -> list[tuple[float, float, float, float]]:
    if profile == "fencing4everyone":
        return [(0.005, 0.005, 0.275, 0.135)]
    if profile == "broadcast":
        return [
            (0.075, 0.775, 0.945, 0.945),  # lower-third names, scores, timer
            (0.905, 0.300, 1.000, 0.535),  # vertical/right score graphic
            (0.885, 0.930, 1.000, 1.000),  # timestamp / channel bug
        ]
    return []


def suppress_overlays(
    image: np.ndarray,
    profile: str,
    margin_fraction: float,
    blur_fraction: float,
) -> np.ndarray:
    height, width = image.shape[:2]
    margin = max(2, round(min(width, height) * margin_fraction))
    cleaned = image.copy()

    for rect in overlay_rectangles(profile):
        x1, y1, x2, y2 = normalized_rect(width, height, rect)
        x1 = max(0, x1 - margin)
        y1 = max(0, y1 - margin)
        x2 = min(width, x2 + margin)
        y2 = min(height, y2 + margin)
        roi = cleaned[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        kernel = max(15, round(min(roi.shape[:2]) * blur_fraction * 4))
        if kernel % 2 == 0:
            kernel += 1
        cleaned[y1:y2, x1:x2] = cv2.GaussianBlur(
            roi, (kernel, kernel), sigmaX=0
        )

    return cleaned


def save_image(image: np.ndarray, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pil = Image.fromarray(image)
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        pil.save(output_path, quality=95, subsampling=0)
    else:
        pil.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Create a separate dataset with static overlays removed."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--margin-fraction", type=float, default=0.006)
    parser.add_argument("--blur-fraction", type=float, default=0.08)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit-clips", type=int, default=None)
    args = parser.parse_args()

    source = Path(args.source).resolve()
    output = Path(args.output).resolve()
    if source == output or source in output.parents:
        raise ValueError("Output must be outside the source dataset.")

    image_paths = sorted(
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    clips: dict[Path, list[Path]] = {}
    for path in image_paths:
        clips.setdefault(path.parent, []).append(path)
    clip_items = list(clips.items())
    if args.limit_clips is not None:
        clip_items = clip_items[: args.limit_clips]

    profile_counts = {"fencing4everyone": 0, "broadcast": 0, "none": 0}
    images_processed = 0
    started = time.time()

    for clip_dir, frame_paths in tqdm(clip_items, desc="clips"):
        representative = frame_paths[len(frame_paths) // 2]
        with Image.open(representative) as raw:
            sample = np.asarray(raw.convert("RGB"))
        profile = detect_profile(sample)
        profile_counts[profile] += 1

        for source_path in frame_paths:
            destination = output / source_path.relative_to(source)
            if destination.exists() and not args.overwrite:
                continue
            with Image.open(source_path) as raw:
                image = np.asarray(raw.convert("RGB"))
            cleaned = suppress_overlays(
                image,
                profile,
                margin_fraction=args.margin_fraction,
                blur_fraction=args.blur_fraction,
            )
            save_image(cleaned, destination)
            images_processed += 1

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
        "clips_considered": len(clip_items),
        "images_total": sum(len(paths) for _, paths in clip_items),
        "images_processed": images_processed,
        "profile_counts": profile_counts,
        "removed_regions": {
            "fencing4everyone": "top-left wordmark, strongly blurred",
            "broadcast": "lower-third, right score graphic, timestamp/channel bug, strongly blurred",
            "none": "no changes",
        },
        "physical_scoreboards_removed": False,
        "elapsed_seconds": time.time() - started,
        "reversible": True,
        "rollback": f"Use the original dataset path: {source}",
    }
    output.mkdir(parents=True, exist_ok=True)
    with open(output / "overlay_cleaning_manifest.json", "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
