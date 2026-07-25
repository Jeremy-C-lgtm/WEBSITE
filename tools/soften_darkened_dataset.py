"""Create a softer darkened dataset by blending original and darkened frames."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def save_image(image: Image.Image, output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() in {".jpg", ".jpeg"}:
        image.save(output_path, quality=95, subsampling=0)
    else:
        image.save(output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Soften an existing background-darkened dataset."
    )
    parser.add_argument("--original", required=True)
    parser.add_argument("--darkened", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-factor", type=float, default=0.35)
    parser.add_argument("--target-factor", type=float, default=0.70)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.source_factor < args.target_factor <= 1:
        raise ValueError(
            "Expected 0 <= source-factor < target-factor <= 1."
        )

    original_root = Path(args.original).resolve()
    darkened_root = Path(args.darkened).resolve()
    output_root = Path(args.output).resolve()
    if output_root in {original_root, darkened_root}:
        raise ValueError("Output must be a separate directory.")

    # If D = source_factor * original in background regions, this blend gives
    # target_factor while preserving the existing feathered foreground mask.
    original_alpha = (
        (args.target_factor - args.source_factor)
        / (1.0 - args.source_factor)
    )

    original_paths = sorted(
        path for path in original_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    pending = []
    for original_path in original_paths:
        relative = original_path.relative_to(original_root)
        darkened_path = darkened_root / relative
        output_path = output_root / relative
        if not darkened_path.exists():
            raise FileNotFoundError(f"Missing darkened frame: {darkened_path}")
        if args.overwrite or not output_path.exists():
            pending.append((original_path, darkened_path, output_path))

    print(f"original: {original_root}")
    print(f"darkened: {darkened_root}")
    print(f"output: {output_root}")
    print(f"images_total: {len(original_paths)}")
    print(f"images_pending: {len(pending)}")
    print(f"original_blend_alpha: {original_alpha:.6f}")

    started = time.time()
    for original_path, darkened_path, output_path in tqdm(
        pending, desc="softening"
    ):
        with Image.open(original_path) as raw_original:
            original = raw_original.convert("RGB")
        with Image.open(darkened_path) as raw_darkened:
            darkened = raw_darkened.convert("RGB")
        if original.size != darkened.size:
            raise ValueError(
                f"Image-size mismatch: {original_path} and {darkened_path}"
            )
        softened = Image.blend(darkened, original, original_alpha)
        save_image(softened, output_path)

    for path in original_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() in IMAGE_EXTENSIONS:
            continue
        destination = output_root / path.relative_to(original_root)
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

    manifest = {
        "original": str(original_root),
        "darkened_source": str(darkened_root),
        "output": str(output_root),
        "images_total": len(original_paths),
        "images_processed": len(pending),
        "source_background_factor": args.source_factor,
        "target_background_factor": args.target_factor,
        "original_blend_alpha": original_alpha,
        "elapsed_seconds": time.time() - started,
        "mask_mode": "preserved_from_darkened_source",
        "reversible": True,
        "rollback": f"Use the original dataset path: {original_root}",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    with open(
        output_root / "darkening_manifest.json", "w", encoding="utf-8"
    ) as handle:
        json.dump(manifest, handle, indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
