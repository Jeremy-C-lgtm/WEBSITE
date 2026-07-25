"""
Summarize the latest dataset/training changes and compare against the prior run.

Run from the project root:
    python summary_changes.py
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parent

PREVIOUS_METRICS = ROOT / "logs" / "rocm_anti_collapse_15epoch" / "training_metrics.csv"
PARTIAL_NEW_METRICS = (
    ROOT / "logs" / "rocm_anti_collapse_15epoch_flips_20260511" / "training_metrics.csv"
)
PARTIAL_HSA_METRICS = (
    ROOT
    / "logs"
    / "rocm_anti_collapse_15epoch_flips_hsa_fix_20260511"
    / "training_metrics.csv"
)


def pct(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.2f}%"


def read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def as_float(row: dict[str, str], key: str) -> float | None:
    value = row.get(key)
    if value in (None, ""):
        return None
    return float(value)


def best_row(rows: list[dict[str, str]], key: str) -> dict[str, str] | None:
    valid = [row for row in rows if as_float(row, key) is not None]
    if not valid:
        return None
    return max(valid, key=lambda row: as_float(row, key) or float("-inf"))


def count_dirs(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for child in path.iterdir() if child.is_dir())


def print_run_summary(title: str, path: Path) -> None:
    rows = read_metrics(path)
    print(f"\n{title}")
    print(f"metrics: {path.relative_to(ROOT) if path.exists() else path}")
    if not rows:
        print("status: no metrics found")
        return

    final = rows[-1]
    best_acc = best_row(rows, "val_accuracy")
    best_f1 = best_row(rows, "val_f1_macro")

    print(f"epochs logged: {len(rows)}")
    print(
        "final epoch: "
        f"{final.get('epoch')} | "
        f"train_acc={pct(as_float(final, 'train_accuracy'))} | "
        f"val_acc={pct(as_float(final, 'val_accuracy'))} | "
        f"val_f1={pct(as_float(final, 'val_f1_macro'))}"
    )
    if best_acc:
        print(
            "best val accuracy: "
            f"epoch {best_acc.get('epoch')} | "
            f"val_acc={pct(as_float(best_acc, 'val_accuracy'))} | "
            f"val_f1={pct(as_float(best_acc, 'val_f1_macro'))}"
        )
    if best_f1:
        print(
            "best val macro F1: "
            f"epoch {best_f1.get('epoch')} | "
            f"val_acc={pct(as_float(best_f1, 'val_accuracy'))} | "
            f"val_f1={pct(as_float(best_f1, 'val_f1_macro'))}"
        )


def main() -> None:
    person_a = count_dirs(ROOT / "training data" / "person_a")
    person_b = count_dirs(ROOT / "training data" / "person_b")
    no_point = count_dirs(ROOT / "training data" / "no_point")
    raw_left = sum(1 for _ in (ROOT / "etc" / "sorted_clips" / "left").glob("*.mp4"))
    raw_right = sum(1 for _ in (ROOT / "etc" / "sorted_clips" / "right").glob("*.mp4"))

    actual_total = person_a + person_b
    effective_per_side = actual_total
    effective_total = actual_total * 2

    print("Sabre Referee System - Change Summary")
    print("=" * 44)

    print("\nChanges made")
    print("- Imported clips 4d into raw sorted clips and extracted frames into training data.")
    print("- Added label-swapped horizontal flip expansion for training only.")
    print("  person_a flipped becomes person_b; person_b flipped becomes person_a.")
    print("- Replaced resize behavior with full-frame letterbox resizing to avoid cropping fencers.")
    print("- Added minor Gaussian blur regularization: gaussian_blur_prob=0.15.")
    print("- Narrowed JPEG compression range to jpeg_quality=[90, 100].")
    print("- Kept no_point out of training targets; labels remain binary.")

    print("\nCurrent clip counts")
    print(f"raw sorted left mp4 clips:  {raw_left}")
    print(f"raw sorted right mp4 clips: {raw_right}")
    print(f"training data/person_a:     {person_a}")
    print(f"training data/person_b:     {person_b}")
    print(f"training data/no_point:     {no_point}")
    print(f"actual binary total:        {actual_total}")
    print(f"effective after flips:      {effective_total} total")
    print(f"effective person_a side:    {effective_per_side}")
    print(f"effective person_b side:    {effective_per_side}")

    print_run_summary("Previous accuracy before newest changes", PREVIOUS_METRICS)
    print_run_summary("Partial newest-change run before ROCm abort", PARTIAL_NEW_METRICS)
    print_run_summary("Partial HSA workaround retry", PARTIAL_HSA_METRICS)

    print("\nNotes")
    print("- The completed prior-run comparison comes from the pre-change metrics CSV.")
    print("- The newest-change runs are partial only; do not treat them as final 15-epoch results.")
    print("- A full new comparison needs an uninterrupted training run after the ROCm issue is settled.")


if __name__ == "__main__":
    main()
