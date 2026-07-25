import csv
from pathlib import Path

import cv2


CLIP_DIR = Path("screen_recording_score_clips_trimmed")
DELETE_NUMBERS = {2, 8, 9, 20}
EXTRA_TRIMS = {
    5: 0.75,
    6: 0.75,
    24: 4.5,
}


def clip_number(path):
    return int(path.name.split("_")[1])


def trim_from_end(path, seconds):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    keep_frames = max(1, frames - int(round(seconds * fps)))

    tmp = path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not write {tmp}")

    written = 0
    while written < keep_frames:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    tmp.replace(path)
    return frames / fps, written / fps


def main():
    removed_dir = CLIP_DIR / "_removed_manual"
    removed_dir.mkdir(exist_ok=True)

    rows_by_clip = {}
    manifest = CLIP_DIR / "manifest_trimmed.csv"
    if manifest.exists():
        with manifest.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows_by_clip[row["clip"]] = row

    deleted = []
    trimmed = []
    for clip in sorted(CLIP_DIR.glob("clip_*.mp4")):
        num = clip_number(clip)
        if num in DELETE_NUMBERS:
            target = removed_dir / clip.name
            clip.replace(target)
            deleted.append(target.name)
            rows_by_clip.pop(clip.name, None)
            continue
        if num in EXTRA_TRIMS:
            before, after = trim_from_end(clip, EXTRA_TRIMS[num])
            row = rows_by_clip.get(clip.name)
            if row is not None:
                row["manual_extra_trim_from_end_sec"] = f"{EXTRA_TRIMS[num]:.2f}"
                row["manual_adjusted_duration_sec"] = f"{after:.2f}"
            trimmed.append((clip.name, EXTRA_TRIMS[num], before, after))

    remaining_rows = []
    for clip in sorted(CLIP_DIR.glob("clip_*.mp4")):
        row = rows_by_clip.get(clip.name, {"clip": clip.name})
        remaining_rows.append(row)

    adjusted_manifest = CLIP_DIR / "manifest_trimmed_manual_adjusted.csv"
    fieldnames = []
    for row in remaining_rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with adjusted_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(remaining_rows)

    print("Deleted/moved:", len(deleted), deleted)
    for name, seconds, before, after in trimmed:
        print(f"Trimmed {name}: -{seconds:.2f}s, {before:.2f}s -> {after:.2f}s")
    print("Remaining clips:", len(list(CLIP_DIR.glob("clip_*.mp4"))))
    print(adjusted_manifest)


if __name__ == "__main__":
    main()
