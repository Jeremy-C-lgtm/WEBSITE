import csv
import re
from pathlib import Path

import cv2


DATASET = Path("training data")
SOURCES = [
    Path("screen_recording_score_clips_trimmed"),
    Path("screen_recording_2_score_clips"),
]
SIDE_TO_CLASS = {
    "left": "person_a",
    "right": "person_b",
}
IMPORT_LOG = Path("logs/imported_screen_recording_clips_20260628.csv")


def active_clips(source):
    return sorted(source.glob("clip_*.mp4"))


def side_from_name(path):
    match = re.match(r"clip_\d+_(left|right)_point_", path.name)
    if not match:
        raise ValueError(f"Cannot determine side from {path.name}")
    return match.group(1)


def next_index(class_dir):
    max_index = -1
    for child in class_dir.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch(r"clip_(\d+)", child.name)
        if match:
            max_index = max(max_index, int(match.group(1)))
    return max_index + 1


def extract_frames(video_path, clip_dir):
    clip_dir.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    count = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        out = clip_dir / f"frame_{count:06d}.jpg"
        if not cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            cap.release()
            raise RuntimeError(f"Cannot write {out}")
        count += 1
    cap.release()
    if count == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")
    return count


def main():
    IMPORT_LOG.parent.mkdir(parents=True, exist_ok=True)
    next_by_class = {
        class_name: next_index(DATASET / class_name)
        for class_name in SIDE_TO_CLASS.values()
    }
    rows = []

    for source in SOURCES:
        if not source.exists():
            raise FileNotFoundError(source)
        for video in active_clips(source):
            side = side_from_name(video)
            class_name = SIDE_TO_CLASS[side]
            index = next_by_class[class_name]
            next_by_class[class_name] += 1
            clip_name = f"clip_{index:04d}"
            dest = DATASET / class_name / clip_name
            frames = extract_frames(video, dest)
            rows.append(
                {
                    "source_folder": str(source),
                    "source_clip": video.name,
                    "side": side,
                    "class": class_name,
                    "dest_clip": str(dest),
                    "frame_count": frames,
                }
            )
            print(f"{video} -> {dest} ({frames} frames)")

    with IMPORT_LOG.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Imported {len(rows)} clips")
    print(IMPORT_LOG)


if __name__ == "__main__":
    main()
