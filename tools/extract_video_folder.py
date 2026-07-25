"""Extract every frame from each video in a folder into one clip directory."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    source = Path(args.source)
    output = Path(args.output)
    videos = sorted(
        path for path in source.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )

    for video in videos:
        clip_dir = output / video.stem
        clip_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {video}")

        index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_path = clip_dir / f"frame_{index:06d}.jpg"
            if not cv2.imwrite(str(frame_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f"Cannot write {frame_path}")
            index += 1
        cap.release()
        print(f"{video.name}: {index} frames")


if __name__ == "__main__":
    main()
