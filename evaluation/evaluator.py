"""
Evaluator — computes comprehensive metrics on a DataLoader split.

Metrics computed:
  - Loss (cross-entropy, no smoothing — for comparability)
  - Overall accuracy
  - Per-class precision, recall, F1
  - Macro-averaged F1 (primary metric for imbalanced datasets)
  - Confusion matrix (logged as a matplotlib figure)

The evaluator is called every N epochs during training and once on the
held-out test set after training.
"""

import os
from pathlib import Path
from typing import Dict, Optional

_mpl_config_dir = Path("logs") / "matplotlib"
_mpl_config_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_config_dir))

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend — safe for server/training loops
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader


class Evaluator:
    """
    Args:
        cfg:    full config dict
        device: torch device for inference
    """

    def __init__(self, cfg: dict, device: torch.device):
        self.cfg = cfg
        self.device = device
        self.class_names = cfg["class_names"]
        self.log_dir = Path(cfg["paths"]["log_dir"])
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._criterion = nn.CrossEntropyLoss()
        self.temperature = cfg.get("inference", {}).get("temperature", 1.0)
        if self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}.")

    def evaluate(
        self,
        model: nn.Module,
        loader: DataLoader,
        split: str = "val",
        epoch: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Run a full evaluation pass.

        Args:
            model:  model to evaluate (moved to self.device internally)
            loader: DataLoader for the split
            split:  "val" or "test" — used for metric key prefixes and logging
            epoch:  if provided, confusion matrix plot is named with epoch

        Returns:
            dict of metric_name → float
        """
        model.eval()
        model.to(self.device)

        all_preds = []
        all_labels = []
        total_loss = 0.0
        total_samples = 0
        num_classes = len(self.class_names)
        prob_sums = torch.zeros(num_classes, dtype=torch.float32)

        with torch.no_grad():
            for batch in loader:
                clips, labels = batch[:2]
                frame_mask = batch[2] if len(batch) == 3 else None
                clips = clips.to(self.device)
                labels = labels.to(self.device)
                if frame_mask is not None:
                    frame_mask = frame_mask.to(self.device)

                logits = model(clips, frame_mask=frame_mask)
                calibrated_logits = logits / self.temperature
                loss = self._criterion(calibrated_logits, labels)

                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

                preds = logits.argmax(dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.cpu().tolist())
                prob_sums += F.softmax(calibrated_logits.detach().cpu(), dim=1).sum(dim=0)

        avg_loss = total_loss / max(total_samples, 1)
        accuracy = sum(p == l for p, l in zip(all_preds, all_labels)) / max(total_samples, 1)

        if total_samples == 0:
            print(f"[WARNING] {split} loader returned no samples — skipping metrics.")
            return {f"{split}_loss": float("nan"), f"{split}_accuracy": float("nan"),
                    f"{split}_f1_macro": float("nan")}

        # Per-class and macro metrics
        class_labels = list(range(len(self.class_names)))
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_preds, average=None, labels=class_labels,
            zero_division=0,
        )
        macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0,
                            labels=class_labels)

        metrics: Dict[str, float] = {
            f"{split}_loss": avg_loss,
            f"{split}_accuracy": accuracy,
            f"{split}_f1_macro": macro_f1,
        }
        pred_counts = np.bincount(all_preds, minlength=num_classes)
        true_counts = np.bincount(all_labels, minlength=num_classes)

        # Per-class metrics
        for i, name in enumerate(self.class_names):
            metrics[f"{split}_precision_{name}"] = precision[i]
            metrics[f"{split}_recall_{name}"] = recall[i]
            metrics[f"{split}_f1_{name}"] = f1[i]
            metrics[f"{split}_pred_count_{name}"] = int(pred_counts[i])
            metrics[f"{split}_true_count_{name}"] = int(true_counts[i])
            metrics[f"{split}_mean_prob_{name}"] = float(prob_sums[i].item() / max(total_samples, 1))

        # Console report
        if self.cfg["evaluation"]["log_per_class_metrics"]:
            print(f"\n--- {split.upper()} Evaluation"
                  + (f" (epoch {epoch})" if epoch else "") + " ---")
            print(
                classification_report(
                    all_labels,
                    all_preds,
                    labels=class_labels,
                    target_names=self.class_names,
                    zero_division=0,
                )
            )
            pred_text = ", ".join(
                f"{name}={int(pred_counts[i])}" for i, name in enumerate(self.class_names)
            )
            prob_text = ", ".join(
                f"{name}={metrics[f'{split}_mean_prob_{name}']:.3f}"
                for name in self.class_names
            )
            print(f"Prediction counts: {pred_text}")
            print(f"Mean probabilities: {prob_text}")

        # Confusion matrix plot
        if self.cfg["evaluation"]["log_confusion_matrix"]:
            suffix = f"_epoch{epoch}" if epoch else ""
            self._save_confusion_matrix(
                all_labels, all_preds, split=split, suffix=suffix
            )

        return metrics

    def _save_confusion_matrix(
        self,
        labels,
        preds,
        split: str,
        suffix: str = "",
    ):
        cm = confusion_matrix(labels, preds, labels=list(range(len(self.class_names))))
        # Normalise to percentages per row
        cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm_norm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            ax=ax,
            vmin=0,
            vmax=1,
        )
        # Overlay raw counts
        for i in range(len(self.class_names)):
            for j in range(len(self.class_names)):
                ax.text(
                    j + 0.5, i + 0.72,
                    f"n={cm[i, j]}",
                    ha="center", va="center",
                    fontsize=8, color="grey",
                )

        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"Confusion Matrix — {split}{suffix}")
        plt.tight_layout()

        path = self.log_dir / f"confusion_matrix_{split}{suffix}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
