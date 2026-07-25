"""
Temporal aggregation module — reasons across the sequence of frame features.

Architecture:
  1. Learnable positional encoding (sinusoidal initialisation)
  2. Transformer encoder (multi-head self-attention + FFN blocks)
  3. [CLS] token aggregation → single sequence representation

The Transformer allows the model to attend to the most informative moments
(e.g. the frame where the blade contact occurs) regardless of position.
"""

import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    """
    Adds sinusoidal positional encodings to a sequence of embeddings.
    The encodings are fixed (not learned) but a learned scale factor
    is applied so the model can suppress them if needed.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model) with positional encoding added
        """
        if x.size(1) > self.pe.size(1):
            raise RuntimeError(
                f"Clip has {x.size(1)} frames, but positional encoding only "
                f"supports {self.pe.size(1)}. Increase data.num_frames."
            )
        x = x + self.scale * self.pe[:, : x.size(1)]
        return self.dropout(x)


class TemporalTransformer(nn.Module):
    """
    Transformer encoder for temporal reasoning over frame features.

    A learned [CLS] token is prepended; its final hidden state is used as
    the sequence-level representation for classification.

    Args:
        d_model:          feature dimension (must match FrameEncoder out_dim)
        nhead:            number of attention heads
        num_layers:       number of transformer encoder layers
        dim_feedforward:  inner dimension of the FFN (defaults to 4× d_model)
        dropout:          dropout applied throughout
        max_seq_len:      maximum clip length in frames
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        num_layers: int,
        dim_feedforward: int = 0,
        dropout: float = 0.1,
        max_seq_len: int = 512,
    ):
        super().__init__()
        if dim_feedforward == 0:
            dim_feedforward = 4 * d_model

        self.pos_enc = SinusoidalPositionalEncoding(
            d_model, max_len=max_seq_len, dropout=dropout
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,   # Pre-LN for training stability
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
        )
        self.d_model = d_model

    def forward(
        self,
        frame_feats: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            frame_feats: (B, T, d_model) — sequence of per-frame feature vectors
        Returns:
            (B, d_model) — CLS token output representing the whole clip
        """
        # Add positional encoding
        seq = self.pos_enc(frame_feats)

        # Transformer encoder
        padding_mask = None
        if frame_mask is not None:
            padding_mask = ~frame_mask.bool()
        out = self.transformer(seq, src_key_padding_mask=padding_mask)

        # Mean-pool real frame tokens so padding never contributes.
        if frame_mask is None:
            return out.mean(dim=1)

        valid = frame_mask.to(dtype=out.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (out * valid).sum(dim=1) / denom


class TemporalMeanPool(nn.Module):
    """Cheap temporal baseline that averages frame embeddings."""

    def forward(
        self,
        frame_feats: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if frame_mask is None:
            return frame_feats.mean(dim=1)

        valid = frame_mask.to(dtype=frame_feats.dtype).unsqueeze(-1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        return (frame_feats * valid).sum(dim=1) / denom


class TemporalAttentionPool(nn.Module):
    """Learned single-query attention pooling over frame embeddings."""

    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
        )

    def forward(
        self,
        frame_feats: torch.Tensor,
        frame_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        scores = self.score(frame_feats).squeeze(-1)
        if frame_mask is not None:
            scores = scores.masked_fill(~frame_mask.bool(), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (frame_feats * weights).sum(dim=1)


def build_temporal_aggregator(
    aggregator: str,
    d_model: int,
    nhead: int,
    num_layers: int,
    dropout: float,
    max_seq_len: int,
) -> nn.Module:
    """Build the configured temporal aggregation module."""
    if aggregator == "transformer":
        return TemporalTransformer(
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dropout=dropout,
            max_seq_len=max_seq_len,
        )
    if aggregator == "mean_pool":
        return TemporalMeanPool()
    if aggregator == "attention_pool":
        return TemporalAttentionPool(d_model=d_model, dropout=dropout)
    raise ValueError(
        "temporal_aggregator must be 'transformer', 'mean_pool', or "
        f"'attention_pool', got {aggregator!r}."
    )
