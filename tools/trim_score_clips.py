import csv
from pathlib import Path

import cv2


SOURCE_DIR = Path("screen_recording_score_clips")
OUT_DIR = Path("screen_recording_score_clips_trimmed")


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return cap, fps, frames, (width, height)


def trim_clip(src, dst, remove_seconds):
    cap, fps, frames, size = video_info(src)
    keep_frames = max(1, frames - int(round(remove_seconds * fps)))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(dst), fourcc, fps, size)
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not write {dst}")
    written = 0
    while written < keep_frames:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    return frames / fps, written / fps


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest_path = SOURCE_DIR / "manifest.csv"
    with manifest_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            src = SOURCE_DIR / row["clip"]
            duration = float(row["duration_sec"])
            remove = 1.25 if duration < 5.0 else 2.0
            dst_name = src.stem + f"_trimmed_minus_{remove:g}s.mp4"
            dst = OUT_DIR / dst_name
            original_duration, trimmed_duration = trim_clip(src, dst, remove)
            new_row = dict(row)
            new_row["source_clip"] = row["clip"]
            new_row["clip"] = dst_name
            new_row["trim_removed_from_end_sec"] = f"{remove:.2f}"
            new_row["original_duration_sec"] = f"{original_duration:.2f}"
            new_row["trimmed_duration_sec"] = f"{trimmed_duration:.2f}"
            rows.append(new_row)

    out_manifest = OUT_DIR / "manifest_trimmed.csv"
    with out_manifest.open("w", newline="", encoding="utf-8") as f:
        fieldnames = list(rows[0].keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} trimmed clips to {OUT_DIR}")
    print(out_manifest)


if __name__ == "__main__":
    main()
