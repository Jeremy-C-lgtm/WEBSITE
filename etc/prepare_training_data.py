"""
prepare_training_data.py

Single-pass script that:
  1. Reads every MP4 from good_clips/
  2. Determines the scoring fencer (left / right) from the filename
  3. Trims trailing / mid-clip black sections with a forward scan
  4. Extracts the usable frames as JPEG files
  5. Places them into the directory layout the training pipeline expects:

        training_data/
            person_a/          ← left fencer scored
                clip_0000/
                    frame_000000.jpg
                    frame_000001.jpg
                    ...
                clip_0001/
                    ...
            person_b/          ← right fencer scored
                clip_0000/
                    ...
        problem_clips/
            no_label/          ← filename had no left/right
            bad_video/         ← OpenCV could not open / zero fps or frames
            trim_failed/       ← fewer than MIN_CLIP_FRAMES usable frames

Usage:
    python prepare_training_data.py
    python prepare_training_data.py --input good_clips --output training_data
"""

import argparse
import re
import shutil
import sys
from pathlib import Path

import cv2

# ── Tuneable constants ───────────────────────────────────────────────────────
BLACK_MEAN_THRESHOLD = 8     # 0-255 mean brightness; at or below → black frame
BLACK_RUN_MIN_FRAMES = 15    # consecutive black frames before we call it a "black section"
JPEG_QUALITY         = 95    # 0-100; higher = larger files / better quality
MIN_CLIP_FRAMES      = 5     # discard clip if fewer usable frames remain
# ─────────────────────────────────────────────────────────────────────────────

LABEL_TO_CLASS = {
    "left":  "person_a",
    "right": "person_b",
}


def extract_label(stem: str) -> str | None:
    """Return 'left' or 'right' from the last direction word in the filename stem."""
    matches = list(re.finditer(r"\b(left|right)\b", stem, re.IGNORECASE))
    return matches[-1].group(1).lower() if matches else None


def find_trim_end(cap: cv2.VideoCapture) -> int:
    """
    Scan the entire clip forward and return the index of the last frame that
    precedes the first significant black section (>= BLACK_RUN_MIN_FRAMES
    consecutive black frames).

    Handles the pattern:
        [real action] [long black padding] [stray frames] [tail]
    A backward-only scan would stop at the stray frames and miss the true cut.
    """
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    last_bright     = 0
    black_run       = 0
    black_run_start = 0

    for idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        mean = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
        if mean <= BLACK_MEAN_THRESHOLD:
            if black_run == 0:
                black_run_start = idx
            black_run += 1
            if black_run >= BLACK_RUN_MIN_FRAMES:
                return max(0, black_run_start - 1)
        else:
            black_run = 0
            last_bright = idx

    return last_bright


def extract_frames(cap: cv2.VideoCapture, trim_end: int, out_dir: Path) -> int:
    """
    Read frames 0..trim_end (inclusive) from cap and write them as JPEGs.

    Returns the number of frames written.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    written = 0
    for idx in range(trim_end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frame_path = out_dir / f"frame_{idx:06d}.jpg"
        cv2.imwrite(
            str(frame_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY],
        )
        written += 1

    return written


def process_clip(
    src: Path,
    class_out_dir: Path,
    clip_index: int,
    problem_dirs: dict,
    label_override: str | None = None,
) -> str:
    """
    Process one clip.  Returns one of:
        "ok", "no_label", "bad_video", "too_short"
    """
    stem = src.stem

    # 1. Determine label
    label = label_override or extract_label(stem)
    if label is None:
        print(f"  [no label]  {src.name}")
        shutil.copy2(src, problem_dirs["no_label"] / src.name)
        return "no_label"

    # 2. Open video
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"  [bad video] {src.name}")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "bad_video"

    fps    = cap.get(cv2.CAP_PROP_FPS)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total <= 0:
        cap.release()
        print(f"  [bad video] {src.name}  (fps={fps}, frames={total})")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "bad_video"

    # 3. Find trim point (forward scan for first sustained black section)
    trim_end = find_trim_end(cap)

    if trim_end < MIN_CLIP_FRAMES - 1:
        cap.release()
        print(f"  [too short] {src.name}  (only {trim_end + 1} usable frames)")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "too_short"

    # 4. Extract frames
    clip_dir = class_out_dir / f"clip_{clip_index:04d}"
    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    n_written = extract_frames(cap, trim_end, clip_dir)
    cap.release()

    trimmed_note = (
        f" (trimmed {total - trim_end - 1} frames, {(total-trim_end-1)/fps:.2f}s)"
        if trim_end < total - 1
        else ""
    )
    print(
        f"  [ok]  {LABEL_TO_CLASS[label]}/clip_{clip_index:04d}/  "
        f"{n_written} frames  ({n_written/fps:.2f}s){trimmed_note}  ← {src.name}"
    )
    return "ok"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="good_clips",    help="Directory of source MP4s")
    parser.add_argument("--output", default="training_data", help="Output training dataset root")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        sys.exit(f"Input directory not found: {input_dir}")

    # Create binary class dirs.
    for cls in ("person_a", "person_b"):
        (output_dir / cls).mkdir(parents=True, exist_ok=True)

    problem_dirs = {
        "no_label":  Path("problem_clips/no_label"),
        "bad_video": Path("problem_clips/bad_video"),
    }
    for d in problem_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    clips = [(src, None) for src in sorted(input_dir.glob("*.mp4"))]
    for label in ("left", "right"):
        label_dir = input_dir / label
        if label_dir.exists():
            clips.extend((src, label) for src in sorted(label_dir.glob("*.mp4")))
    if not clips:
        sys.exit(f"No MP4 files found in {input_dir}")

    print(f"\nPreparing {len(clips)} clips → {output_dir}/\n")

    # Per-class counters so clip indices don't collide
    class_counts: dict[str, int] = {"person_a": 0, "person_b": 0}
    totals = {"ok": 0, "no_label": 0, "bad_video": 0, "too_short": 0}

    for src, label_override in clips:
        label = label_override or extract_label(src.stem)
        if label is None:
            # process_clip will handle logging + copying
            process_clip(src, output_dir / "person_a", 0, problem_dirs)
            totals["no_label"] += 1
            continue

        cls        = LABEL_TO_CLASS[label]
        clip_idx   = class_counts[cls]
        result     = process_clip(
            src,
            output_dir / cls,
            clip_idx,
            problem_dirs,
            label_override=label_override,
        )

        if result == "ok":
            class_counts[cls] += 1
        totals[result] = totals.get(result, 0) + 1

    # Summary
    a_clips = class_counts["person_a"]
    b_clips = class_counts["person_b"]
    a_frames = sum(
        len(list((output_dir / "person_a" / f"clip_{i:04d}").glob("*.jpg")))
        for i in range(a_clips)
    )
    b_frames = sum(
        len(list((output_dir / "person_b" / f"clip_{i:04d}").glob("*.jpg")))
        for i in range(b_clips)
    )

    print(f"""
Done.
  person_a (left)  : {a_clips:3d} clips  {a_frames:5d} frames
  person_b (right) : {b_clips:3d} clips  {b_frames:5d} frames
  no_label         : {totals['no_label']:3d}  → problem_clips/no_label/
  bad_video        : {totals['bad_video']:3d}  → problem_clips/bad_video/
  too_short        : {totals.get('too_short', 0):3d}  → problem_clips/bad_video/
""")


if __name__ == "__main__":
    main()
