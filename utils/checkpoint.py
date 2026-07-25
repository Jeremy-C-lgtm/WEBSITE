"""
CheckpointManager — saves model state dicts with metric tracking.

Keeps:
  - The single best checkpoint (based on a configurable metric)
  - The most recent checkpoint (useful for resuming)

Checkpoint file format:
    {
        "epoch": int,
        "model_state_dict": ...,
        "optimizer_state_dict": ...,
        "metrics": dict,
        "cfg": dict,           ← config is embedded so predictor is self-contained
    }
"""

import shutil
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import Optimizer


class CheckpointManager:
    """
    Args:
        checkpoint_dir:    directory to save checkpoints
        save_best_metric:  metric key to track (higher is better unless "loss" in name)
    """

    def __init__(self, checkpoint_dir: str, save_best_metric: str = "val_f1_macro"):
        self.dir = Path(checkpoint_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_best_metric = save_best_metric
        self._higher_is_better = "loss" not in save_best_metric.lower()
        self.best_value = float("-inf") if self._higher_is_better else float("inf")
        self.best_path: Optional[Path] = None

    def save(
        self,
        epoch: int,
        model: nn.Module,
        optimizer: Optimizer,
        metrics: dict,
        cfg: Optional[dict] = None,
    ):
        state = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "metrics": metrics,
        }
        if cfg is not None:
            state["cfg"] = cfg

        # Always save latest
        latest_path = self.dir / "latest.pt"
        torch.save(state, latest_path)

        # Save best
        metric_val = metrics.get(self.save_best_metric)
        if metric_val is None or (isinstance(metric_val, float) and metric_val != metric_val):
            return  # nan or missing

        is_better = (
            metric_val > self.best_value
            if self._higher_is_better
            else metric_val < self.best_value
        )
        if is_better:
            self.best_value = metric_val
            best_path = self.dir / "best.pt"
            # WSL cannot always apply Linux chmod metadata on Windows-mounted
            # files, so copy bytes only instead of file mode bits.
            shutil.copyfile(latest_path, best_path)
            self.best_path = best_path
            print(
                f"  -> New best checkpoint saved "
                f"({self.save_best_metric}={metric_val:.4f})"
            )

    @staticmethod
    def load(path: str, device: Optional[torch.device] = None) -> dict:
        """Load a checkpoint dict from disk."""
        return torch.load(path, map_location=device or "cpu", weights_only=False)
