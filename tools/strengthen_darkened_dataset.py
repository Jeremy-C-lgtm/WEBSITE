"""Create a stronger darkened dataset while preserving an existing stable mask."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True)
    parser.add_argument("--darkened", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-factor", type=float, required=True)
    parser.add_argument("--target-factor", type=float, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if not 0 <= args.target_factor < args.source_factor < 1:
        raise ValueError("Expected 0 <= target-factor < source-factor < 1.")

    original_root = Path(args.original).resolve()
    darkened_root = Path(args.darkened).resolve()
    output_root = Path(args.output).resolve()
    scale = (1.0 - args.target_factor) / (1.0 - args.source_factor)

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

    started = time.time()
    for original_path, darkened_path, output_path in tqdm(pending, desc="strengthening"):
        with Image.open(original_path) as raw:
            original = np.asarray(raw.convert("RGB"), dtype=np.float32)
        with Image.open(darkened_path) as raw:
            darkened = np.asarray(raw.convert("RGB"), dtype=np.float32)
        # Existing D = O + mask_effect. Scale the effect to reach the lower
        # target background factor while preserving the same feathered mask.
        strengthened = original + scale * (darkened - original)
        strengthened = np.clip(strengthened, 0, 255).astype(np.uint8)
        save_image(Image.fromarray(strengthened), output_path)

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
        "effect_scale": scale,
        "mask_mode": "preserved_from_darkened_source",
        "one_fencer_masks_possible": False,
        "elapsed_seconds": time.time() - started,
        "reversible": True,
        "rollback": f"Use the original dataset path: {original_root}",
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "darkening_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
