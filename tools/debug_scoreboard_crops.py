from pathlib import Path

import cv2

from extract_scoreboard_timeline import crop_score, find_colored_boxes


video = Path("screen_recording.mp4")
out = Path("screen_recording_samples/score_crop_debug")
out.mkdir(parents=True, exist_ok=True)
times = [1, 11, 31, 41, 51, 61, 81, 101, 131, 151, 161, 181]

cap = cv2.VideoCapture(str(video))
for t in times:
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if not ok:
        continue
    boxes = find_colored_boxes(frame)
    annotated = frame.copy()
    for side, box in boxes.items():
        x, y, w, h, _ = box
        color = (0, 0, 255) if side == "left" else (0, 255, 0)
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 4)
        crop = crop_score(frame, box, side)
        cv2.imwrite(str(out / f"{t:03d}_{side}_scorecrop.jpg"), crop)
        cv2.putText(annotated, side, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.imwrite(str(out / f"{t:03d}_annotated.jpg"), annotated)
cap.release()
