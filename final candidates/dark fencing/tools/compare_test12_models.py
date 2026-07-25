"""Compare original and darkened checkpoints on matching test12 clips."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference import FencingPredictor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-frames", required=True)
    parser.add_argument("--darkened-frames", required=True)
    parser.add_argument("--original-checkpoint", required=True)
    parser.add_argument("--darkened-checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    original_root = Path(args.original_frames)
    darkened_root = Path(args.darkened_frames)
    original_predictor = FencingPredictor.from_checkpoint(
        args.original_checkpoint, device=args.device
    )
    darkened_predictor = FencingPredictor.from_checkpoint(
        args.darkened_checkpoint, device=args.device
    )

    rows = []
    for original_clip in sorted(path for path in original_root.iterdir() if path.is_dir()):
        darkened_clip = darkened_root / original_clip.name
        original = original_predictor.predict_from_dir(original_clip)
        darkened = darkened_predictor.predict_from_dir(darkened_clip)
        row = {
            "clip": original_clip.name,
            "original_prediction": original.predicted_label,
            "original_confidence": original.confidence,
            "original_probabilities": original.probabilities,
            "darkened_prediction": darkened.predicted_label,
            "darkened_confidence": darkened.confidence,
            "darkened_probabilities": darkened.probabilities,
        }
        rows.append(row)
        print(
            f"{original_clip.name}\t"
            f"original={original.predicted_label} ({original.confidence:.3f})\t"
            f"darkened={darkened.predicted_label} ({darkened.confidence:.3f})"
        )

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
