"""
TrainingLogger — writes per-epoch metrics to a CSV and a simple text log.

This keeps a permanent record of every training run without requiring
a heavyweight experiment tracking dependency.
"""

import csv
from pathlib import Path
from typing import Dict


class TrainingLogger:
    """
    Args:
        log_dir: directory where log files are written
    """

    def __init__(self, log_dir: str, resume_existing: bool = False):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._csv_path = self.log_dir / "training_metrics.csv"
        self._txt_path = self.log_dir / "training_log.txt"
        self._csv_file = None
        self._csv_writer = None
        self._headers_written = False
        self._fieldnames = []
        self._rows = []

        if resume_existing and self._csv_path.exists():
            with open(self._csv_path, newline="") as f:
                reader = csv.DictReader(f)
                self._fieldnames = list(reader.fieldnames or [])
                self._rows = list(reader)
            if self._fieldnames:
                self._csv_file = open(self._csv_path, "a", newline="")
                self._csv_writer = csv.DictWriter(
                    self._csv_file,
                    fieldnames=self._fieldnames,
                )
                self._headers_written = True

    def log_epoch(self, epoch: int, metrics: Dict[str, float]):
        row = {"epoch": epoch, **metrics}
        self._rows.append(row)
        new_fields = [key for key in row.keys() if key not in self._fieldnames]

        # CSV
        if not self._headers_written or new_fields:
            self._fieldnames.extend(new_fields)
            if self._csv_file:
                self._csv_file.close()
            self._csv_file = open(self._csv_path, "w", newline="")
            self._csv_writer = csv.DictWriter(
                self._csv_file,
                fieldnames=self._fieldnames,
            )
            self._csv_writer.writeheader()
            self._headers_written = True
            for saved_row in self._rows:
                self._csv_writer.writerow(self._format_row(saved_row))
            self._csv_file.flush()
        else:
            self._csv_writer.writerow(self._format_row(row))
            self._csv_file.flush()

        # Plain text
        with open(self._txt_path, "a") as f:
            parts = [f"epoch={epoch}"] + [
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in metrics.items()
            ]
            f.write("  ".join(parts) + "\n")

    def _format_row(self, row: Dict[str, float]):
        return {
            key: (f"{value:.6f}" if isinstance(value, float) else value)
            for key, value in row.items()
        }

    def close(self):
        if self._csv_file:
            self._csv_file.close()
