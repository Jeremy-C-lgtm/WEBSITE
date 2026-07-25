import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def open_video(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frames / fps if fps else 0
    return cap, fps, frames, width, height, duration


def save_samples(video, out_dir, every=10.0, start=0.0, max_samples=80):
    out_dir.mkdir(parents=True, exist_ok=True)
    cap, fps, frames, width, height, duration = open_video(video)
    manifest = {
        "video": str(video),
        "fps": fps,
        "frames": frames,
        "width": width,
        "height": height,
        "duration": duration,
        "samples": [],
    }
    t = start
    idx = 0
    while t <= duration and idx < max_samples:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        name = f"sample_{idx:03d}_{t:07.2f}s.jpg"
        cv2.imwrite(str(out_dir / name), frame)
        manifest["samples"].append({"time": t, "file": name})
        t += every
        idx += 1
    cap.release()
    (out_dir / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def contact_sheet(sample_dir, out_path, thumb_width=360, cols=3):
    files = sorted(sample_dir.glob("sample_*.jpg"))
    thumbs = []
    for file in files:
        img = cv2.imread(str(file))
        if img is None:
            continue
        scale = thumb_width / img.shape[1]
        thumb = cv2.resize(img, (thumb_width, int(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        label = file.stem.split("_")[-1]
        cv2.rectangle(thumb, (0, 0), (thumb_width, 30), (0, 0, 0), -1)
        cv2.putText(thumb, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        thumbs.append(thumb)
    if not thumbs:
        raise RuntimeError("No sample images found")
    rows = int(np.ceil(len(thumbs) / cols))
    h = max(t.shape[0] for t in thumbs)
    sheet = np.full((rows * h, cols * thumb_width, 3), 245, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r * h : r * h + thumb.shape[0], c * thumb_width : c * thumb_width + thumb.shape[1]] = thumb
    cv2.imwrite(str(out_path), sheet)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("screen_recording_samples"))
    parser.add_argument("--every", type=float, default=10.0)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--max-samples", type=int, default=80)
    parser.add_argument("--sheet", type=Path, default=Path("screen_recording_samples/contact_sheet.jpg"))
    args = parser.parse_args()

    manifest = save_samples(args.video, args.out_dir, args.every, args.start, args.max_samples)
    contact_sheet(args.out_dir, args.sheet)
    print(json.dumps({k: manifest[k] for k in ["fps", "frames", "width", "height", "duration"]}, indent=2))
    print(args.sheet)


if __name__ == "__main__":
    main()
