from __future__ import annotations

import math

import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t[None]
        t = t.reshape(-1, 1)
        half = self.dim // 2
        if half == 0:
            return t
        device, dtype = t.device, t.dtype
        freqs = torch.exp(
            torch.linspace(0.0, math.log(10_000.0), steps=half, device=device, dtype=dtype) * -1.0
        )
        angles = t * freqs[None, :]
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < self.dim:
            emb = torch.cat([emb, t], dim=-1)
        return emb
