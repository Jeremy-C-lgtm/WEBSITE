"""Create a labeled contact sheet of the deterministic 20-frame sample."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from data.sampling import sample_partitioned_indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    clip = Path(args.clip)
    paths = sorted(
        path for path in clip.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    indices = sample_partitioned_indices(len(paths), mode="eval")

    thumb_width, thumb_height = 240, 160
    label_height = 30
    columns, rows = 5, 4
    sheet = Image.new(
        "RGB",
        (columns * thumb_width, rows * (thumb_height + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for position, index in enumerate(indices):
        with Image.open(paths[index]) as raw:
            image = raw.convert("RGB")
        image.thumbnail((thumb_width, thumb_height))
        x = (position % columns) * thumb_width
        y = (position // columns) * (thumb_height + label_height)
        paste_x = x + (thumb_width - image.width) // 2
        paste_y = y + (thumb_height - image.height) // 2
        sheet.paste(image, (paste_x, paste_y))
        percentage = 100 * index / max(len(paths) - 1, 1)
        label = f"Sample {position + 1}: frame {index} ({percentage:.1f}%)"
        draw.text((x + 8, y + thumb_height + 8), label, fill="black", font=font)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95)
    print(f"indices={indices}")
    print(output.resolve())


if __name__ == "__main__":
    main()
