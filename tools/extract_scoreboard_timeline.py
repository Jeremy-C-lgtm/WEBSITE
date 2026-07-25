import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def find_colored_boxes(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red1 = cv2.inRange(hsv, (0, 70, 70), (12, 255, 255))
    red2 = cv2.inRange(hsv, (165, 70, 70), (180, 255, 255))
    red = cv2.bitwise_or(red1, red2)
    green = cv2.inRange(hsv, (35, 60, 60), (90, 255, 255))
    masks = [("left", red), ("right", green)]
    found = {}
    for side, mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            area = w * h
            if area < 1500 or w < 50 or h < 12:
                continue
            if y > frame.shape[0] * 0.65:
                continue
            boxes.append((x, y, w, h, area))
        if boxes:
            boxes.sort(key=lambda b: b[4], reverse=True)
            found[side] = boxes[0]
    return found


def crop_score(frame, header_box, side):
    x, y, w, h, _ = header_box
    score_y1 = y + int(h * 2.0)
    score_y2 = y + int(h * 7.2)
    if side == "left":
        score_y1 = y + int(h * 0.5)
        score_y2 = y + int(h * 3.8)
        x1 = x + int(w * 1.0)
        x2 = x + int(w * 2.25)
    else:
        x1 = x - int(w * 0.02)
        x2 = x + int(w * 0.48)
    x1 = max(0, x1)
    x2 = min(frame.shape[1], x2)
    y1 = max(0, score_y1)
    y2 = min(frame.shape[0], score_y2)
    return frame[y1:y2, x1:x2]


def white_digit_features(score_crop):
    if score_crop.size == 0:
        return None
    gray = cv2.cvtColor(score_crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if h < score_crop.shape[0] * 0.35 or w < 3:
            continue
        if w * h < 30:
            continue
        parts.append((x, y, w, h))
    if not parts:
        return None
    x1 = min(p[0] for p in parts)
    y1 = min(p[1] for p in parts)
    x2 = max(p[0] + p[2] for p in parts)
    y2 = max(p[1] + p[3] for p in parts)
    digit = bw[y1:y2, x1:x2]
    digit = cv2.resize(digit, (32, 48), interpolation=cv2.INTER_AREA)
    return digit


def build_templates(frame, boxes, known_scores):
    templates = {}
    for side, value in known_scores.items():
        crop = crop_score(frame, boxes[side], side)
        feat = white_digit_features(crop)
        if feat is not None:
            templates[str(value)] = feat
    return templates


def classify_score(feat, templates):
    if feat is None or not templates:
        return None, 0.0
    best_value = None
    best_score = -1
    f = feat.astype(np.float32)
    f = (f - f.mean()) / (f.std() + 1e-6)
    for value, tmpl in templates.items():
        t = tmpl.astype(np.float32)
        t = (t - t.mean()) / (t.std() + 1e-6)
        score = float((f * t).mean())
        if score > best_score:
            best_score = score
            best_value = int(value)
    return best_value, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("screen_recording_samples/score_timeline_raw.json"))
    parser.add_argument("--every", type=float, default=0.5)
    parser.add_argument("--debug-dir", type=Path, default=Path("screen_recording_samples/score_debug"))
    args = parser.parse_args()

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps

    # Seed templates from the clearly visible first frame: 1s score is 0-0.
    cap.set(cv2.CAP_PROP_POS_MSEC, 1000)
    ok, first = cap.read()
    if not ok:
        raise RuntimeError("Could not read seed frame")
    boxes = find_colored_boxes(first)
    templates = build_templates(first, boxes, {"left": 0, "right": 0})

    # Add templates from manually visible reference times in this recording.
    references = [
        (31, {"left": 1, "right": 2}),
        (41, {"left": 1, "right": 3}),
        (51, {"left": 1, "right": 5}),
        (61, {"left": 2, "right": 6}),
        (81, {"left": 3, "right": 8}),
        (91, {"left": 4, "right": 8}),
        (101, {"left": 5, "right": 9}),
        (111, {"left": 6, "right": 10}),
        (131, {"left": 8, "right": 11}),
        (151, {"left": 8, "right": 13}),
        (161, {"left": 10, "right": 13}),
        (181, {"left": 10, "right": 15}),
    ]
    args.debug_dir.mkdir(parents=True, exist_ok=True)
    for t, scores in references:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        boxes = find_colored_boxes(frame)
        for side, value in scores.items():
            if side not in boxes or str(value) in templates:
                continue
            feat = white_digit_features(crop_score(frame, boxes[side], side))
            if feat is not None:
                templates[str(value)] = feat
                cv2.imwrite(str(args.debug_dir / f"template_{value}.png"), feat)

    rows = []
    t = 1.0
    while t <= duration:
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        boxes = find_colored_boxes(frame)
        row = {"time": t, "left": None, "right": None, "left_conf": 0, "right_conf": 0}
        for side in ["left", "right"]:
            if side in boxes:
                feat = white_digit_features(crop_score(frame, boxes[side], side))
                value, conf = classify_score(feat, templates)
                row[side] = value
                row[f"{side}_conf"] = conf
        rows.append(row)
        t += args.every
    cap.release()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"duration": duration, "fps": fps, "rows": rows}, indent=2), encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
