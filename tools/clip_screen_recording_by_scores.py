import csv
from pathlib import Path

import cv2


VIDEO = Path("screen_recording.mp4")
OUT_DIR = Path("screen_recording_score_clips")

# Times are the first visible timestamp where the scoreboard shows the new score.
# Each clip starts at the previous score state and ends when the next score appears.
EVENTS = [
    (7.0, "left", "1-0"),
    (27.0, "right", "1-1"),
    (31.0, "right", "1-2"),
    (36.0, "right", "1-3"),
    (42.0, "right", "1-4"),
    (50.0, "right", "1-5"),
    (54.0, "left", "2-5"),
    (61.0, "right", "2-6"),
    (67.0, "left", "3-6"),
    (73.0, "right", "3-7"),
    (77.0, "right", "3-8"),
    (82.0, "left", "4-8"),
    (92.0, "left", "5-8"),
    (100.0, "right", "5-9"),
    (104.0, "right", "5-10"),
    (109.0, "left", "6-10"),
    (113.0, "left", "7-10"),
    (126.0, "right", "7-11"),
    (131.0, "left", "8-11"),
    (136.0, "right", "8-12"),
    (142.0, "right", "8-13"),
    (152.0, "left", "9-13"),
    (158.0, "left", "10-13"),
    (174.0, "right", "10-14"),
    (181.0, "right", "10-15"),
]


def write_clip(cap, out_path, fps, size, start_sec, end_sec):
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open writer for {out_path}")
    for _ in range(max(0, end_frame - start_frame)):
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
    writer.release()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {VIDEO}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    size = (width, height)

    rows = []
    start = 1.0
    for idx, (end, side, score) in enumerate(EVENTS, start=1):
        name = f"clip_{idx:02d}_{side}_point_score_{score.replace('-', '_')}_{start:06.2f}s_to_{end:06.2f}s.mp4"
        out_path = OUT_DIR / name
        write_clip(cap, out_path, fps, size, start, end)
        rows.append(
            {
                "clip": name,
                "point_side": side,
                "score_after": score,
                "start_sec": f"{start:.2f}",
                "end_sec": f"{end:.2f}",
                "duration_sec": f"{end - start:.2f}",
            }
        )
        start = end

    cap.release()
    manifest = OUT_DIR / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} clips to {OUT_DIR}")
    print(manifest)


if __name__ == "__main__":
    main()
