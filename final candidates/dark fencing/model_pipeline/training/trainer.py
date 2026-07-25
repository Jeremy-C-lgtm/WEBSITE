"""
Trainer — orchestrates the full training loop.

Features:
  - Mixed-precision training (torch.amp) for GPU speed
  - Gradient clipping to prevent exploding gradients
  - Cosine annealing LR schedule with linear warmup
  - Backbone freeze for early epochs (freeze_backbone_epochs)
  - Early stopping on validation loss
  - Best-checkpoint saving based on a configurable metric
  - Per-epoch evaluation via the Evaluator
"""

import math
import time
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn
try:
    from torch.amp import GradScaler, autocast
except ImportError:
    from torch.amp import autocast
    from torch.cuda.amp import GradScaler
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from evaluation.evaluator import Evaluator
from utils.checkpoint import CheckpointManager
from utils.logger import TrainingLogger

from .losses import build_loss


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.counter = 0
        self.should_stop = False

    def step(self, val_loss: float) -> bool:
        if val_loss < self.best - self.min_delta:
            self.best = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def _build_scheduler(optimizer, num_warmup_steps: int, num_training_steps: int) -> LambdaLR:
    """Linear warmup followed by cosine decay to 0."""

    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            return float(current_step) / max(1, num_warmup_steps)
        progress = float(current_step - num_warmup_steps) / max(
            1, num_training_steps - num_warmup_steps
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda)


class Trainer:
    """
    Args:
        model:         RefereeModel instance
        train_loader:  DataLoader for training clips
        val_loader:    DataLoader for validation clips
        cfg:           full config dict
        class_weights: optional tensor for weighted loss (handles imbalance)
        device:        torch device
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        cfg: dict,
        class_weights: Optional[torch.Tensor] = None,
        device: Optional[torch.device] = None,
        test_loader: Optional[DataLoader] = None,
        test_every: Optional[int] = None,
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.cfg = cfg
        self.device = device or torch.device("cpu")

        train_cfg = cfg["training"]
        self.epochs = train_cfg["epochs"]
        self.freeze_epochs = cfg["model"]["freeze_backbone_epochs"]
        self.grad_clip = train_cfg["gradient_clip_norm"]
        self.use_amp = train_cfg["mixed_precision"] and self.device.type == "cuda"
        self.eval_every = cfg["evaluation"]["eval_every_n_epochs"]
        self.test_every = test_every
        self.class_names = cfg["class_names"]
        self.stop_train_accuracy = train_cfg.get("stop_train_accuracy")
        self.stop_train_accuracy_patience = int(
            train_cfg.get("stop_train_accuracy_patience", 1)
        )
        self._train_accuracy_target_count = 0

        # Loss
        cw = class_weights.to(self.device) if class_weights is not None else None
        self.criterion = build_loss(cfg, cw)

        # Optimiser — separate LR for backbone vs rest
        base_lr = train_cfg["learning_rate"]
        param_groups = model.get_parameter_groups(
            backbone_lr_multiplier=train_cfg["backbone_lr_multiplier"],
            base_lr=base_lr,
        )
        optimizer_name = train_cfg.get("optimizer", "adamw").lower()
        if optimizer_name == "adamw":
            optimizer_cls = AdamW
        elif optimizer_name == "adam":
            optimizer_cls = Adam
        else:
            raise ValueError(
                "training.optimizer must be 'adamw' or 'adam', "
                f"got {optimizer_name!r}."
            )
        self.optimizer = optimizer_cls(param_groups, weight_decay=train_cfg["weight_decay"])

        # Scheduler (steps per epoch × epochs)
        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * self.epochs
        warmup_steps = steps_per_epoch * train_cfg["warmup_epochs"]
        self.scheduler = _build_scheduler(self.optimizer, warmup_steps, total_steps)

        # Mixed precision scaler (cuda only — not created for MPS/CPU)
        self.scaler = GradScaler(device="cuda", enabled=self.use_amp) if self.use_amp else None

        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=train_cfg["early_stopping_patience"],
            min_delta=train_cfg["early_stopping_min_delta"],
        )

        # Evaluation + checkpointing + logging
        self.evaluator = Evaluator(cfg, self.device)
        self.checkpoint_mgr = CheckpointManager(
            checkpoint_dir=cfg["paths"]["checkpoint_dir"],
            save_best_metric=cfg["evaluation"]["save_best_metric"],
        )
        self.logger = TrainingLogger(log_dir=cfg["paths"]["log_dir"])

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def train(self, start_epoch: int = 1):
        """Run the full training loop."""
        self.model.to(self.device)
        print(f"\nTraining on device: {self.device}")
        print(f"Epochs: {start_epoch}-{self.epochs}  |  AMP: {self.use_amp}\n")

        for epoch in range(start_epoch, self.epochs + 1):
            # Backbone freeze schedule
            if epoch <= self.freeze_epochs:
                self.model.freeze_backbone()
            else:
                self.model.unfreeze_backbone()

            t0 = time.time()
            train_metrics = self._train_epoch(epoch)
            elapsed = time.time() - t0

            # Evaluate on validation set
            if epoch % self.eval_every == 0:
                val_metrics = self.evaluator.evaluate(self.model, self.val_loader, split="val")
            else:
                val_metrics = {"val_loss": float("nan")}

            if self.test_loader is not None and self.test_every and epoch % self.test_every == 0:
                test_metrics = self.evaluator.evaluate(self.model, self.test_loader, split="test")
            else:
                test_metrics = {}

            # Log everything
            all_metrics = {**train_metrics, **val_metrics, **test_metrics, "epoch_time_s": elapsed}
            self.logger.log_epoch(epoch, all_metrics)
            self._print_epoch(epoch, all_metrics, elapsed)

            # Checkpoint
            self.checkpoint_mgr.save(
                epoch=epoch,
                model=self.model,
                optimizer=self.optimizer,
                metrics=all_metrics,
                cfg=self.cfg,
            )

            if self.stop_train_accuracy is not None:
                if train_metrics["train_accuracy"] >= self.stop_train_accuracy:
                    self._train_accuracy_target_count += 1
                else:
                    self._train_accuracy_target_count = 0
                if (
                    self._train_accuracy_target_count
                    >= self.stop_train_accuracy_patience
                ):
                    print(
                        "\nTraining accuracy target reached at epoch "
                        f"{epoch}: {train_metrics['train_accuracy']:.3f} >= "
                        f"{self.stop_train_accuracy:.3f}."
                    )
                    break

            # Early stopping
            if not math.isnan(val_metrics.get("val_loss", float("nan"))):
                if self.early_stopping.step(val_metrics["val_loss"]):
                    print(f"\nEarly stopping triggered at epoch {epoch}.")
                    break

        self.logger.close()
        print("\nTraining complete.")
        print(f"Best checkpoint saved to: {self.checkpoint_mgr.best_path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _train_epoch(self, epoch: int) -> dict:
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        num_classes = len(self.class_names)
        pred_counts = torch.zeros(num_classes, dtype=torch.long)
        true_counts = torch.zeros(num_classes, dtype=torch.long)
        prob_sums = torch.zeros(num_classes, dtype=torch.float32)

        for batch in self.train_loader:
            clips, labels = batch[:2]
            frame_mask = None
            if len(batch) == 3:
                frame_mask = batch[2]
            clips = clips.to(self.device)
            labels = labels.to(self.device)
            if frame_mask is not None:
                frame_mask = frame_mask.to(self.device)

            self.optimizer.zero_grad()

            if self.use_amp:
                with autocast(device_type="cuda", enabled=True):
                    logits = self.model(clips, frame_mask=frame_mask)
                    loss = self.criterion(logits, labels)
                loss_val = loss.item()
                if math.isnan(loss_val) or math.isinf(loss_val):
                    print("  [skip] NaN/Inf loss — skipping update")
                    self.scheduler.step()
                    continue
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                logits = self.model(clips, frame_mask=frame_mask)
                loss = self.criterion(logits, labels)
                loss_val = loss.item()
                if math.isnan(loss_val) or math.isinf(loss_val):
                    print("  [skip] NaN/Inf loss — skipping update")
                    self.scheduler.step()
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            self.scheduler.step()

            total_loss += loss_val * labels.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            pred_counts += torch.bincount(
                preds.detach().cpu(),
                minlength=num_classes,
            )
            true_counts += torch.bincount(
                labels.detach().cpu(),
                minlength=num_classes,
            )
            prob_sums += torch.softmax(logits.detach().cpu(), dim=1).sum(dim=0)

        avg_loss = total_loss / max(total, 1)
        accuracy = correct / max(total, 1)
        current_lr = self.scheduler.get_last_lr()[1]  # Main param group LR
        metrics = {
            "train_loss": avg_loss,
            "train_accuracy": accuracy,
            "lr": current_lr,
        }
        for i, name in enumerate(self.class_names):
            metrics[f"train_pred_count_{name}"] = int(pred_counts[i].item())
            metrics[f"train_true_count_{name}"] = int(true_counts[i].item())
            metrics[f"train_mean_prob_{name}"] = float(prob_sums[i].item() / max(total, 1))
        return metrics

    def _format_counts(self, metrics: dict, prefix: str) -> str:
        parts = []
        for name in self.class_names:
            value = metrics.get(f"{prefix}_pred_count_{name}")
            if value is not None:
                parts.append(f"{name}:{int(value)}")
        return "[" + ", ".join(parts) + "]" if parts else "[]"

    def _print_epoch(self, epoch: int, metrics: dict, elapsed: float):
        train_loss = metrics.get("train_loss", float("nan"))
        train_acc = metrics.get("train_accuracy", float("nan"))
        val_loss = metrics.get("val_loss", float("nan"))
        val_acc = metrics.get("val_accuracy", float("nan"))
        val_f1 = metrics.get("val_f1_macro", float("nan"))
        test_acc = metrics.get("test_accuracy")
        test_f1 = metrics.get("test_f1_macro")
        lr = metrics.get("lr", float("nan"))
        train_pred = self._format_counts(metrics, "train")
        val_pred = self._format_counts(metrics, "val")

        print(
            f"Epoch {epoch:3d} | "
            f"train_loss={train_loss:.4f}  train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f}  val_acc={val_acc:.3f}  val_f1={val_f1:.3f} | "
            f"train_pred={train_pred}  val_pred={val_pred} | "
            f"lr={lr:.2e} | {elapsed:.1f}s"
        )
        if test_acc is not None and test_f1 is not None:
            print(f"           test_acc={test_acc:.3f}  test_f1={test_f1:.3f}")
