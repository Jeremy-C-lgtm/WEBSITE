"""
Loss function builder.

Uses PyTorch's built-in CrossEntropyLoss which supports both label_smoothing
and per-class weights natively since PyTorch 1.10. This avoids custom tensor
indexing operations that can trigger MPS backend bugs on Apple Silicon.
"""

import torch
import torch.nn as nn


def build_loss(cfg: dict, class_weights: torch.Tensor = None) -> nn.Module:
    """
    Build the training loss from config.

    Label smoothing prevents overconfidence; class_weights handle imbalance.
    Both are handled by nn.CrossEntropyLoss directly for MPS compatibility.
    """
    smoothing = cfg["training"]["label_smoothing"]
    return nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=smoothing,
    )
