import csv
from pathlib import Path

import cv2


VIDEO = Path("screen_recording_2.mp4")
OUT_DIR = Path("screen_recording_2_score_clips")

# Visible scoring clips only. Review/desktop/pause ranges are intentionally skipped.
# Times are based on the first visible scoreboard change in the 1-second sheets.
CLIPS = [
    (1.0, 11.0, "right", "0-1"),
    (11.0, 17.0, "right", "0-2"),
    (17.0, 27.0, "left", "1-2"),
    (27.0, 40.0, "left", "2-2"),
    # 40-57 contains video review / long pause.
    (57.0, 64.0, "right", "2-3"),
    (64.0, 76.0, "right", "2-4"),
    (76.0, 87.0, "left", "3-4"),
    (87.0, 101.0, "left", "4-4"),
    (101.0, 114.0, "right", "4-5"),
    (114.0, 130.0, "right", "4-6"),
    (130.0, 142.0, "right", "4-7"),
    (142.0, 154.0, "left", "5-7"),
    # 154-156 contains video review.
    (156.0, 168.0, "right", "5-8"),
    (168.0, 178.0, "right", "5-9"),
    # 178-193 contains scoreboard overlay / desktop / review. Score resumes at 5-10.
    (193.0, 201.0, "left", "6-10"),
    (201.0, 214.0, "right", "6-11"),
    (214.0, 230.0, "right", "6-12"),
    (230.0, 247.0, "right", "6-13"),
    (247.0, 256.0, "left", "7-13"),
    (256.0, 276.0, "left", "8-13"),
    (276.0, 293.0, "right", "8-14"),
    (293.0, 308.0, "left", "9-14"),
    (308.0, 323.0, "right", "9-15"),
]

SKIPPED_RANGES = [
    ("review_pause", 40.0, 57.0),
    ("review_pause", 154.0, 156.0),
    ("review_desktop_overlay", 178.0, 193.0),
    ("post_match_review", 323.0, 332.0),
]


def write_clip(cap, out_path, fps, size, start_sec, end_sec):
    start_frame = int(round(start_sec * fps))
    end_frame = int(round(end_sec * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not write {out_path}")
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
    for idx, (start, end, side, score) in enumerate(CLIPS, start=1):
        name = f"clip_{idx:02d}_{side}_point_score_{score.replace('-', '_')}_{start:06.2f}s_to_{end:06.2f}s.mp4"
        write_clip(cap, OUT_DIR / name, fps, size, start, end)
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
    cap.release()

    with (OUT_DIR / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with (OUT_DIR / "skipped_ranges.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["reason", "start_sec", "end_sec", "duration_sec"])
        writer.writeheader()
        for reason, start, end in SKIPPED_RANGES:
            writer.writerow(
                {
                    "reason": reason,
                    "start_sec": f"{start:.2f}",
                    "end_sec": f"{end:.2f}",
                    "duration_sec": f"{end - start:.2f}",
                }
            )

    print(f"Wrote {len(rows)} clips to {OUT_DIR}")
    print(OUT_DIR / "manifest.csv")
    print(OUT_DIR / "skipped_ranges.csv")


if __name__ == "__main__":
    main()
