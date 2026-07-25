from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from inference import FencingPredictor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--output-json", required=True)
    args = parser.parse_args()

    root = Path(args.frames)
    predictor = FencingPredictor.from_checkpoint(args.checkpoint, device=args.device)
    rows = []
    for clip_dir in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name):
        result = predictor.predict_from_dir(clip_dir)
        probs = result.probabilities
        rows.append(
            {
                "clip": clip_dir.name,
                "prediction": result.predicted_label,
                "confidence": result.confidence,
                "person_a_probability": probs.get("person_a"),
                "person_b_probability": probs.get("person_b"),
            }
        )
        print(
            f"{clip_dir.name}\t{result.predicted_label}\t"
            f"conf={result.confidence:.3f}\t"
            f"a={probs.get('person_a'):.3f}\t"
            f"b={probs.get('person_b'):.3f}"
        )

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    Path(args.output_json).write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
