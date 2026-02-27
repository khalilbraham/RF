from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict

import torch

from ..geometry.laplacian import ReducedLaplacianChart


@dataclass
class ProjectionConfig:
    temperature: float = 0.25
    sinkhorn_iters: int = 80
    hard_threshold: float = 0.5
    min_keep_score: float = 1e-4


@dataclass
class ProjectionResult:
    A_soft: torch.Tensor
    A_hard: torch.Tensor
    L_hard: torch.Tensor
    metrics: Dict[str, float]
    config: ProjectionConfig

    def asdict(self) -> dict:
        return {
            "metrics": self.metrics,
            "config": asdict(self.config),
        }


def _zero_diag(X: torch.Tensor) -> torch.Tensor:
    return X - torch.diag_embed(torch.diagonal(X, dim1=-2, dim2=-1))


def soft_capacity_sinkhorn(
    affinity: torch.Tensor,
    valency: torch.Tensor,
    config: ProjectionConfig,
) -> torch.Tensor:
    """Symmetric capacity-constrained entropic scaling (Sinkhorn-style relaxation).

    This is a practical approximation for the inequality-constrained b-matching relaxation.
    """
    X = torch.sigmoid(affinity / max(config.temperature, 1e-6))
    X = 0.5 * (X + X.T)
    X = _zero_diag(X).clamp(0.0, 1.0)

    v = valency.to(device=X.device, dtype=X.dtype).clamp(min=0.0)
    one = torch.ones_like(v)
    for _ in range(config.sinkhorn_iters):
        row_sum = X.sum(dim=-1).clamp(min=1e-12)
        scale = torch.minimum(one, v / row_sum)
        X = scale[:, None] * X * scale[None, :]
        X = 0.5 * (X + X.T)
        X = _zero_diag(X).clamp(0.0, 1.0)
    return X


def greedy_capacity_round(
    A_soft: torch.Tensor,
    valency: torch.Tensor,
    *,
    hard_threshold: float = 0.5,
    min_keep_score: float = 1e-4,
) -> torch.Tensor:
    n = A_soft.shape[0]
    A_soft = 0.5 * (A_soft + A_soft.T)
    A_soft = _zero_diag(A_soft).clamp(0.0, 1.0)
    v = valency.to(device=A_soft.device, dtype=torch.int64).clone()

    A = torch.zeros_like(A_soft)
    deg = torch.zeros(n, dtype=torch.int64, device=A_soft.device)
    i_idx, j_idx = torch.triu_indices(n, n, offset=1, device=A_soft.device)
    scores = A_soft[i_idx, j_idx]
    order = torch.argsort(scores, descending=True)
    for idx in order.tolist():
        s = float(scores[idx].item())
        if s < min_keep_score:
            break
        i = int(i_idx[idx].item())
        j = int(j_idx[idx].item())
        if deg[i] >= v[i] or deg[j] >= v[j]:
            continue
        if s < hard_threshold and torch.all(deg >= torch.minimum(v, torch.ones_like(v))):
            continue
        A[i, j] = 1.0
        A[j, i] = 1.0
        deg[i] += 1
        deg[j] += 1
    return A


def project_laplacian_to_adjacency(
    chart: ReducedLaplacianChart,
    L_cont: torch.Tensor,
    valency: torch.Tensor,
    config: ProjectionConfig | None = None,
) -> ProjectionResult:
    config = config or ProjectionConfig()
    A_cont = chart.adjacency_from_laplacian(L_cont, clamp=True)
    A_soft = soft_capacity_sinkhorn(A_cont, valency, config=config)
    A_hard = greedy_capacity_round(
        A_soft,
        valency,
        hard_threshold=config.hard_threshold,
        min_keep_score=config.min_keep_score,
    )
    L_hard = chart.laplacian_from_adjacency(A_hard)

    deg_hard = A_hard.sum(dim=-1)
    deg_soft = A_soft.sum(dim=-1)
    metrics = {
        "degree_violation_max": float((deg_hard - valency.to(deg_hard)).clamp(min=0).max().item()),
        "soft_degree_violation_max": float((deg_soft - valency.to(deg_soft)).clamp(min=0).max().item()),
        "projection_frobenius_laplacian": float(torch.linalg.norm(L_hard - L_cont).item()),
        "projection_frobenius_adjacency": float(torch.linalg.norm(A_hard - A_cont).item()),
        "hard_edge_count": float((A_hard.sum() / 2).item()),
        "soft_edge_mass": float((A_soft.sum() / 2).item()),
    }
    return ProjectionResult(A_soft=A_soft, A_hard=A_hard, L_hard=L_hard, metrics=metrics, config=config)
