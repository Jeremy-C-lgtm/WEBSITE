"""
RefereeModel - full end-to-end sabre fencing point classifier.

Pipeline:
    clip (B, T, C, H, W)
        -> FrameEncoder applied to each frame -> (B, T, temporal_dim)
        -> TemporalTransformer -> (B, temporal_dim)
        -> Classifier head -> (B, num_classes)
        -> softmax -> probabilities + argmax -> predicted class + confidence

Classes:
    0 = person_a scores
    1 = person_b scores
"""

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import FrameEncoder
from .temporal import build_temporal_aggregator


@dataclass
class PredictionResult:
    predicted_class: int
    predicted_label: str
    confidence: float
    probabilities: Dict[str, float]


CLASS_NAMES: List[str] = ["person_a", "person_b"]


class RefereeModel(nn.Module):
    """
    Args:
        backbone_name: timm model identifier
        pretrained: use ImageNet pretrained weights
        temporal_dim: hidden dimension for the transformer
        temporal_heads: attention heads in the transformer
        temporal_layers: number of transformer encoder layers
        dropout: dropout probability in the classifier
        attention_dropout: dropout inside transformer attention
        num_classes: 2 for (person_a, person_b)
        num_frames: expected frames per clip (for positional encoding)
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_b0",
        pretrained: bool = True,
        temporal_dim: int = 512,
        temporal_heads: int = 8,
        temporal_layers: int = 4,
        dropout: float = 0.3,
        attention_dropout: float = 0.1,
        num_classes: int = 2,
        num_frames: int = 20,
        frame_chunk_size: int = 32,
        spatial_pooling: str = "left_right",
        temporal_aggregator: str = "transformer",
        use_feature_deltas: bool = False,
    ):
        super().__init__()
        self.frame_chunk_size = frame_chunk_size
        self.use_feature_deltas = use_feature_deltas

        self.frame_encoder = FrameEncoder(
            backbone_name=backbone_name,
            pretrained=pretrained,
            out_dim=temporal_dim,
            spatial_pooling=spatial_pooling,
        )
        self.delta_proj = None
        if use_feature_deltas:
            self.delta_proj = nn.Sequential(
                nn.Linear(temporal_dim, temporal_dim),
                nn.LayerNorm(temporal_dim),
                nn.GELU(),
            )
        self.temporal = build_temporal_aggregator(
            aggregator=temporal_aggregator,
            d_model=temporal_dim,
            nhead=temporal_heads,
            num_layers=temporal_layers,
            dropout=attention_dropout,
            max_seq_len=num_frames,
        )

        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(temporal_dim, temporal_dim // 2),
            nn.GELU(),
            nn.Dropout(p=dropout / 2),
            nn.Linear(temporal_dim // 2, num_classes),
        )

        self._init_classifier_weights()

    def _init_classifier_weights(self):
        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        clips: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            clips: (B, T, C, H, W) batch of frame sequences
        Returns:
            logits: (B, num_classes) raw unnormalised scores
        """
        batch_size, num_frames, channels, height, width = clips.shape

        frames = clips.view(batch_size * num_frames, channels, height, width)
        frame_feats = []
        for chunk in frames.split(self.frame_chunk_size, dim=0):
            frame_feats.append(self.frame_encoder(chunk))
        frame_feats = torch.cat(frame_feats, dim=0)
        frame_feats = frame_feats.view(batch_size, num_frames, -1)
        if self.delta_proj is not None:
            deltas = torch.zeros_like(frame_feats)
            deltas[:, 1:] = frame_feats[:, 1:] - frame_feats[:, :-1]
            frame_feats = frame_feats + self.delta_proj(deltas)

        seq_repr = self.temporal(frame_feats, frame_mask=frame_mask)
        logits = self.classifier(seq_repr)
        return logits

    @torch.no_grad()
    def predict(
        self,
        clips: torch.Tensor,
        class_names: List[str] = CLASS_NAMES,
        frame_mask: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> List[PredictionResult]:
        """
        Convenience method for inference.

        Args:
            clips: (B, T, C, H, W) on the same device as the model
            class_names: ordered list of class label strings
        Returns:
            One PredictionResult per clip in the batch
        """
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        self.eval()
        logits = self.forward(clips, frame_mask=frame_mask)
        probs = F.softmax(logits / temperature, dim=-1)

        results = []
        for prob_vec in probs:
            conf, pred_idx = prob_vec.max(dim=0)
            pred_idx = pred_idx.item()
            results.append(
                PredictionResult(
                    predicted_class=pred_idx,
                    predicted_label=class_names[pred_idx],
                    confidence=conf.item(),
                    probabilities={
                        name: prob_vec[i].item()
                        for i, name in enumerate(class_names)
                    },
                )
            )
        return results

    def freeze_backbone(self):
        self.frame_encoder.freeze()

    def unfreeze_backbone(self):
        self.frame_encoder.unfreeze()

    def get_parameter_groups(
        self,
        backbone_lr_multiplier: float = 0.1,
        base_lr: float = 1e-4,
    ):
        """
        Return parameter groups so the backbone uses a lower learning rate
        than the temporal model and classifier.
        """
        backbone_params = list(self.frame_encoder.backbone.parameters())
        other_params = (
            list(self.frame_encoder.proj.parameters())
            + ([] if self.delta_proj is None else list(self.delta_proj.parameters()))
            + list(self.temporal.parameters())
            + list(self.classifier.parameters())
        )
        return [
            {"params": backbone_params, "lr": base_lr * backbone_lr_multiplier},
            {"params": other_params, "lr": base_lr},
        ]


def build_model(cfg: dict) -> RefereeModel:
    """Instantiate RefereeModel from a config dict."""
    model_cfg = cfg["model"]
    num_frames = int(cfg["data"]["num_frames"])
    return RefereeModel(
        backbone_name=model_cfg["backbone"],
        pretrained=model_cfg["pretrained"],
        temporal_dim=model_cfg["temporal_dim"],
        temporal_heads=model_cfg["temporal_heads"],
        temporal_layers=model_cfg["temporal_layers"],
        dropout=model_cfg["dropout"],
        attention_dropout=model_cfg["attention_dropout"],
        num_classes=model_cfg["num_classes"],
        num_frames=num_frames,
        frame_chunk_size=model_cfg.get("frame_chunk_size", 32),
        spatial_pooling=model_cfg.get("spatial_pooling", "left_right"),
        temporal_aggregator=model_cfg.get("temporal_aggregator", "transformer"),
        use_feature_deltas=model_cfg.get("use_feature_deltas", False),
    )
