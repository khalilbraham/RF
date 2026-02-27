from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from .time_embedding import SinusoidalTimeEmbedding


@dataclass
class VectorFieldConfig:
    z_dim: int
    n_nodes: int
    hidden_dim: int = 256
    depth: int = 4
    time_embed_dim: int = 64
    dropout: float = 0.0


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class DualTimeConditionedMLP(nn.Module):
    """Dual-space vector field v_theta(z_t, t, v)."""

    def __init__(self, config: VectorFieldConfig):
        super().__init__()
        self.config = config
        self.time_embed = SinusoidalTimeEmbedding(config.time_embed_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(config.time_embed_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.valency_proj = nn.Sequential(
            nn.Linear(config.n_nodes, config.hidden_dim),
            nn.SiLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        self.in_proj = nn.Linear(config.z_dim, config.hidden_dim)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(config.hidden_dim, dropout=config.dropout) for _ in range(config.depth)]
        )
        self.out_norm = nn.LayerNorm(config.hidden_dim)
        self.out_proj = nn.Linear(config.hidden_dim, config.z_dim)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        if t.ndim == 0:
            t = t[None]
        if t.ndim == 1:
            t_in = t
        elif t.ndim == 2 and t.shape[-1] == 1:
            t_in = t[:, 0]
        else:
            raise ValueError(f"Unexpected t shape: {tuple(t.shape)}")

        h = self.in_proj(z_t)
        h = h + self.time_proj(self.time_embed(t_in).to(h.dtype))

        # Normalize condition to make it scale-robust across graph sizes/capacities.
        v = valency / (valency.max(dim=-1, keepdim=True).values.clamp(min=1.0))
        h = h + self.valency_proj(v.to(h.dtype))

        for block in self.blocks:
            h = block(h)
        return self.out_proj(self.out_norm(h))
