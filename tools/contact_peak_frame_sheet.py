"""Create a contact sheet showing video frames at strongest audio transients."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


def read_frame(video: Path, seconds: float) -> Image.Image:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, round(seconds * fps)))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read {video} at {seconds:.3f}s")
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--videos", required=True)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--all-candidates", action="store_true")
    args = parser.parse_args()

    videos = Path(args.videos)
    results = json.loads(Path(args.analysis).read_text(encoding="utf-8"))
    selected = []
    for result in results:
        candidates = result["candidates"] if args.all_candidates else result["candidates"][:1]
        selected.extend((result["clip"], candidate) for candidate in candidates)

    cell_width, image_height, label_height = 300, 175, 40
    columns = 5 if args.all_candidates else 3
    rows = (len(selected) + columns - 1) // columns
    sheet = Image.new(
        "RGB",
        (columns * cell_width, rows * (image_height + label_height)),
        "white",
    )
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()

    for position, (clip, candidate) in enumerate(selected):
        seconds = candidate["time_seconds"]
        image = read_frame(videos / f"{clip}.mp4", seconds)
        image.thumbnail((cell_width, image_height))
        x = position % columns * cell_width
        y = position // columns * (image_height + label_height)
        sheet.paste(
            image,
            (x + (cell_width - image.width) // 2, y + (image_height - image.height) // 2),
        )
        draw.text(
            (x + 8, y + image_height + 8),
            f"{clip}: {seconds:.3f}s",
            fill="black",
            font=font,
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output, quality=95)
    print(output.resolve())


if __name__ == "__main__":
    main()
