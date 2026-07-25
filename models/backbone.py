"""
CNN backbone — extracts per-frame spatial feature vectors.

Uses timm (PyTorch Image Models) so any timm backbone can be swapped in
via the config without changing model code.

The backbone preserves left/right spatial evidence before projection; the
temporal model then reasons across the sequence of these vectors.
"""

import timm
import torch
import torch.nn as nn


class FrameEncoder(nn.Module):
    """
    Wraps a timm backbone to encode individual frames.

    The final classification head and global pooling are removed so we can
    keep left/right spatial information before projection.

    Args:
        backbone_name: timm model name, e.g. "efficientnet_b0"
        pretrained:    load ImageNet pretrained weights
        out_dim:       projected feature dimension fed to the temporal model
    """

    def __init__(
        self,
        backbone_name: str,
        pretrained: bool,
        out_dim: int,
        spatial_pooling: str = "left_right",
    ):
        super().__init__()
        if spatial_pooling not in {"left_right", "left_center_right"}:
            raise ValueError(
                "spatial_pooling must be 'left_right' or 'left_center_right', "
                f"got {spatial_pooling!r}."
            )
        self.spatial_pooling = spatial_pooling
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=pretrained,
            num_classes=0,      # Remove classifier
            global_pool="",     # Keep spatial feature map; pool manually below
        )
        num_regions = 3 if spatial_pooling == "left_center_right" else 2
        backbone_feat_dim = self.backbone.num_features * num_regions

        # Linear projection to a fixed temporal_dim regardless of backbone.
        # Input concatenates the configured spatial regions.
        self.proj = nn.Sequential(
            nn.Linear(backbone_feat_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.GELU(),
        )

    @property
    def feature_dim(self) -> int:
        return self.proj[-3].out_features  # out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W) — a single frame per batch item
        Returns:
            (B, out_dim) feature vectors
        """
        fmap = self.backbone.forward_features(x)
        feats = self._spatial_pool(fmap, self.spatial_pooling)
        return self.proj(feats)    # (B, out_dim)

    @staticmethod
    def _spatial_pool(fmap: torch.Tensor, mode: str) -> torch.Tensor:
        """
        Pool the spatial feature map into configured horizontal regions.

        ``left_center_right`` keeps the center column(s) instead of discarding
        them, while still returning one compact frame vector for the temporal
        model.
        """
        if fmap.ndim != 4:
            raise RuntimeError(
                f"Expected spatial feature map (B, C, H, W), got {tuple(fmap.shape)}"
            )

        width = fmap.size(-1)
        if width < 2:
            pooled = fmap.mean(dim=(2, 3))
            repeats = 3 if mode == "left_center_right" else 2
            return torch.cat([pooled] * repeats, dim=1)

        if mode == "left_right":
            mid = width // 2
            left = fmap[:, :, :, :mid]
            right = fmap[:, :, :, mid:] if width % 2 == 0 else fmap[:, :, :, mid + 1:]
            return torch.cat(
                [left.mean(dim=(2, 3)), right.mean(dim=(2, 3))],
                dim=1,
            )

        left_end = max(1, width // 3)
        right_start = min(width - 1, (2 * width) // 3)
        if right_start <= left_end:
            pooled = fmap.mean(dim=(2, 3))
            return torch.cat([pooled, pooled, pooled], dim=1)

        left = fmap[:, :, :, :left_end]
        center = fmap[:, :, :, left_end:right_start]
        right = fmap[:, :, :, right_start:]

        return torch.cat(
            [
                left.mean(dim=(2, 3)),
                center.mean(dim=(2, 3)),
                right.mean(dim=(2, 3)),
            ],
            dim=1,
        )

    def freeze(self):
        """Freeze backbone weights (keep projection trainable)."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze(self):
        """Unfreeze all backbone weights."""
        for param in self.backbone.parameters():
            param.requires_grad = True
