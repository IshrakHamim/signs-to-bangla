"""Transformer encoder over fixed-length landmark sequences, CLS token -> 60-way logits."""
from __future__ import annotations

import torch
from torch import nn

from signs.features import FEAT_DIM


class SignTransformer(nn.Module):
    def __init__(self, num_classes: int = 60, in_dim: int = FEAT_DIM, seq_len: int = 64,
                 d_model: int = 192, layers: int = 4, heads: int = 4, ff: int = 384,
                 dropout: float = 0.2):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model))
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.randn(1, seq_len + 1, d_model) * 0.02)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        # no nested-tensor fast path: there is no padding and it breaks ONNX export
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, seq_len, in_dim) float32 -> logits (B, num_classes)."""
        h = self.embed(x)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], dim=1) + self.pos
        h = self.encoder(self.drop(h))
        return self.head(self.norm(h[:, 0]))


def build_model(cfg: dict) -> SignTransformer:
    m = cfg["model"]
    return SignTransformer(m["num_classes"], FEAT_DIM, cfg["features"]["seq_len"], m["d_model"],
                           m["layers"], m["heads"], m["ff"], m["dropout"])
