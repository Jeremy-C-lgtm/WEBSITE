import csv
from pathlib import Path

import cv2


CLIP_DIR = Path("screen_recording_2_score_clips")
DELETE_NUMBERS = {16, 20}
START_TRIMS = {
    4: 2.5,
    7: 2.5,
    9: 5.0,
    10: 4.0,
    11: 5.5,
    12: 4.5,
    13: 4.5,
    17: 6.0,
    18: 6.0,
    19: 3.5,
    21: 8.0,
    22: 6.0,
    23: 4.0,
}
END_TRIMS = {
    14: 3.0,
    15: 3.0,
    23: 3.0,
}
LABEL_FIXES = {
    4: "right",
}


def clip_number(path):
    return int(path.name.split("_")[1])


def rename_side(path, new_side):
    parts = path.name.split("_")
    old_side = parts[2]
    if old_side == new_side:
        return path
    parts[2] = new_side
    new_path = path.with_name("_".join(parts))
    path.rename(new_path)
    return new_path


def trim_clip(path, start_trim=0.0, end_trim=0.0):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    start_frame = int(round(start_trim * fps))
    end_frame = frames - int(round(end_trim * fps))
    start_frame = min(max(0, start_frame), max(0, frames - 1))
    end_frame = min(max(start_frame + 1, end_frame), frames)

    tmp = path.with_suffix(".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not write {tmp}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    written = 0
    for _ in range(end_frame - start_frame):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()
    tmp.replace(path)
    return frames / fps, written / fps


def read_manifest():
    manifest = CLIP_DIR / "manifest.csv"
    rows = {}
    if manifest.exists():
        with manifest.open("r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rows[int(row["clip"].split("_")[1])] = row
    return rows


def main():
    removed = CLIP_DIR / "_removed_manual"
    removed.mkdir(exist_ok=True)
    rows = read_manifest()
    deleted = []
    adjusted = []

    for path in sorted(CLIP_DIR.glob("clip_*.mp4")):
        num = clip_number(path)
        if num in DELETE_NUMBERS:
            target = removed / path.name
            path.replace(target)
            rows.pop(num, None)
            deleted.append(target.name)
            continue

        if num in LABEL_FIXES:
            path = rename_side(path, LABEL_FIXES[num])
            if num in rows:
                rows[num]["clip"] = path.name
                rows[num]["point_side"] = LABEL_FIXES[num]

        start_trim = START_TRIMS.get(num, 0.0)
        end_trim = END_TRIMS.get(num, 0.0)
        if start_trim or end_trim:
            before, after = trim_clip(path, start_trim, end_trim)
            if num in rows:
                row = rows[num]
                row["clip"] = path.name
                row["manual_start_trim_sec"] = f"{start_trim:.2f}"
                row["manual_end_trim_sec"] = f"{end_trim:.2f}"
                row["manual_original_duration_sec"] = f"{before:.2f}"
                row["manual_adjusted_duration_sec"] = f"{after:.2f}"
                try:
                    row["start_sec"] = f"{float(row['start_sec']) + start_trim:.2f}"
                    row["end_sec"] = f"{float(row['end_sec']) - end_trim:.2f}"
                    row["duration_sec"] = f"{after:.2f}"
                except (KeyError, ValueError):
                    pass
            adjusted.append((num, path.name, start_trim, end_trim, before, after))

    remaining = []
    for path in sorted(CLIP_DIR.glob("clip_*.mp4")):
        num = clip_number(path)
        row = rows.get(num, {"clip": path.name})
        row["clip"] = path.name
        remaining.append(row)

    fieldnames = []
    for row in remaining:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    out_manifest = CLIP_DIR / "manifest_manual_adjusted.csv"
    with out_manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(remaining)

    print("Deleted:", deleted)
    for num, name, start_trim, end_trim, before, after in adjusted:
        print(f"clip {num:02d}: start -{start_trim:.2f}s, end -{end_trim:.2f}s, {before:.2f}s -> {after:.2f}s | {name}")
    print("Remaining clips:", len(remaining))
    print(out_manifest)


if __name__ == "__main__":
    main()
