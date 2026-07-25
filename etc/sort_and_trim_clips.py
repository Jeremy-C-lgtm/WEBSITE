"""
sort_and_trim_clips.py

Reads every MP4 from good_clips/, determines who scored (left / right) by
finding the last occurrence of "left" or "right" in the filename, strips any
trailing black frames, and writes the result to:

    sorted_clips/
        left/    ← left fencer scored
        right/   ← right fencer scored

    problem_clips/
        no_label/      ← filename had no left/right keyword
        bad_video/     ← OpenCV could not decode the file
        trim_failed/   ← ffmpeg re-encode failed

Usage:
    python sort_and_trim_clips.py
    python sort_and_trim_clips.py --input good_clips --output sorted_clips
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

import cv2

# ── Tuneable constants ───────────────────────────────────────────────────────
BLACK_MEAN_THRESHOLD  = 8     # 0-255; frame mean below this → black
BLACK_RUN_MIN_FRAMES  = 15    # consecutive black frames to be counted as a "black section"
MIN_CLIP_FRAMES       = 5     # reject clip if fewer good frames remain
# ─────────────────────────────────────────────────────────────────────────────


def extract_label(filename_stem: str) -> str | None:
    """
    Return 'left' or 'right' by finding the LAST whole-word occurrence of
    either token in the stem (case-insensitive).

    'on the left', 'on the right', etc. are covered because the regex finds
    the bare word regardless of what surrounds it.

    Returns None if neither word is found.
    """
    matches = list(re.finditer(r"\b(left|right)\b", filename_stem, re.IGNORECASE))
    if not matches:
        return None
    return matches[-1].group(1).lower()


def find_trim_end(cap: cv2.VideoCapture) -> int:
    """
    Scan the entire clip forward and return the index of the last frame that
    precedes the first significant black section (>= BLACK_RUN_MIN_FRAMES
    consecutive black frames).

    This correctly handles clips structured as:
        [action] [long black padding] [stray frames] [tail]
    where a backward scan would stop at the stray frames and miss the real cut.

    Returns the 0-based index of the last usable frame.
    """
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    last_bright      = 0    # last frame index that was non-black
    black_run        = 0    # current consecutive black frame count
    black_run_start  = 0    # where the current black run began

    for idx in range(total):
        ok, frame = cap.read()
        if not ok:
            break
        mean = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()
        if mean <= BLACK_MEAN_THRESHOLD:
            if black_run == 0:
                black_run_start = idx
            black_run += 1
            # Once we hit a sustained black section, stop here
            if black_run >= BLACK_RUN_MIN_FRAMES:
                return max(0, black_run_start - 1)
        else:
            black_run = 0
            last_bright = idx

    return last_bright


def trim_with_ffmpeg(src: Path, dst: Path, end_frame: int, fps: float) -> bool:
    """
    Use ffmpeg to cut the clip at `end_frame` (inclusive) and write to `dst`.
    Re-encodes with H.264 so the output is always a well-formed MP4.

    Returns True on success, False on any error.
    """
    duration = (end_frame + 1) / fps

    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-t", f"{duration:.6f}",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "18",            # Near-lossless quality
        "-c:a", "copy",
        "-movflags", "+faststart",
        str(dst),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=120,
    )
    if result.returncode != 0:
        print(f"    [ffmpeg error]\n{result.stderr[-800:]}")
    return result.returncode == 0


def process_clip(src: Path, out_dir: Path, problem_dirs: dict) -> str:
    """
    Process a single clip.  Returns one of:
        "sorted"  — success
        "no_label", "bad_video", "trim_failed"  — put aside
    """
    stem = src.stem

    # ── 1. Determine label ───────────────────────────────────────────────────
    label = extract_label(stem)
    if label is None:
        print(f"  [no label]   {src.name}")
        shutil.copy2(src, problem_dirs["no_label"] / src.name)
        return "no_label"

    # ── 2. Open with OpenCV ─────────────────────────────────────────────────
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        print(f"  [bad video]  {src.name}")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "bad_video"

    fps         = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        print(f"  [bad video]  {src.name}  (fps={fps}, frames={total_frames})")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "bad_video"

    # ── 3. Find end of real content ─────────────────────────────────────────
    trim_end = find_trim_end(cap)
    cap.release()

    if trim_end < MIN_CLIP_FRAMES:
        print(f"  [bad video]  {src.name}  (only {trim_end+1} usable frames)")
        shutil.copy2(src, problem_dirs["bad_video"] / src.name)
        return "bad_video"

    was_trimmed = trim_end < (total_frames - 1)
    trimmed_note = f" → trimmed at frame {trim_end}/{total_frames-1}" if was_trimmed else ""

    # ── 4. Write output ─────────────────────────────────────────────────────
    dst = out_dir / label / src.name
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not was_trimmed:
        # No black frames — just copy, no re-encode needed
        shutil.copy2(src, dst)
        print(f"  [ok / copy]  {src.name}  → {label}/")
        return "sorted"

    ok = trim_with_ffmpeg(src, dst, trim_end, fps)
    if not ok:
        dst.unlink(missing_ok=True)
        shutil.copy2(src, problem_dirs["trim_failed"] / src.name)
        print(f"  [trim fail]  {src.name}")
        return "trim_failed"

    print(f"  [ok / trim]  {src.name}  → {label}/{trimmed_note}")
    return "sorted"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",  default="good_clips",   help="Input directory of MP4s")
    parser.add_argument("--output", default="sorted_clips", help="Output directory")
    args = parser.parse_args()

    input_dir  = Path(args.input)
    output_dir = Path(args.output)

    if not input_dir.exists():
        sys.exit(f"Input directory not found: {input_dir}")

    # Create output dirs
    for label in ("left", "right"):
        (output_dir / label).mkdir(parents=True, exist_ok=True)

    problem_dirs = {
        "no_label":    Path("problem_clips/no_label"),
        "bad_video":   Path("problem_clips/bad_video"),
        "trim_failed": Path("problem_clips/trim_failed"),
    }
    for d in problem_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    clips = sorted(input_dir.glob("*.mp4"))
    if not clips:
        sys.exit(f"No MP4 files found in {input_dir}")

    print(f"\nProcessing {len(clips)} clips from '{input_dir}' ...\n")

    counts = {"sorted": 0, "no_label": 0, "bad_video": 0, "trim_failed": 0}
    for clip in clips:
        result = process_clip(clip, output_dir, problem_dirs)
        counts[result] += 1

    # ── Summary ──────────────────────────────────────────────────────────────
    left_n  = len(list((output_dir / "left").glob("*.mp4")))
    right_n = len(list((output_dir / "right").glob("*.mp4")))

    print(f"""
Done.
  sorted     : {counts['sorted']}  (left={left_n}, right={right_n})
  no label   : {counts['no_label']}  → problem_clips/no_label/
  bad video  : {counts['bad_video']}  → problem_clips/bad_video/
  trim failed: {counts['trim_failed']}  → problem_clips/trim_failed/
""")


if __name__ == "__main__":
    main()
