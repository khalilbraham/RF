from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import torch

from ..geometry.laplacian import ReducedLaplacianChart
from ..geometry.mirror_map import DegreeBarrierMirrorMap


def _connected_components_count(A: torch.Tensor) -> int:
    n = A.shape[0]
    seen = torch.zeros(n, dtype=torch.bool)
    comps = 0
    for root in range(n):
        if seen[root]:
            continue
        comps += 1
        stack = [root]
        seen[root] = True
        while stack:
            i = stack.pop()
            nbrs = torch.where(A[i] > 0.5)[0].tolist()
            for j in nbrs:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
    return comps


def graph_statistics_vector(chart: ReducedLaplacianChart, A: torch.Tensor) -> torch.Tensor:
    A = 0.5 * (A + A.T)
    A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1))
    n = A.shape[0]
    deg = A.sum(dim=-1)
    num_edges = deg.sum() / 2.0
    density = num_edges / max(n * (n - 1) / 2.0, 1.0)

    # Triangle count for simple graphs (binary or weighted approximation).
    triangles = torch.trace(A @ A @ A) / 6.0
    tri_density = triangles / max(n * (n - 1) * (n - 2) / 6.0, 1.0)

    # Average local clustering coefficient (binary thresholded).
    A_bin = (A > 0.5).to(A.dtype)
    local_cs = []
    for i in range(n):
        nbrs = torch.where(A_bin[i] > 0.5)[0]
        k = nbrs.numel()
        if k < 2:
            local_cs.append(torch.tensor(0.0, dtype=A.dtype, device=A.device))
            continue
        sub = A_bin[nbrs][:, nbrs]
        e_sub = (sub.sum() - torch.diagonal(sub).sum()) / 2.0
        local_cs.append((2.0 * e_sub) / (k * (k - 1)))
    avg_clustering = torch.stack(local_cs).mean()

    L = chart.laplacian_from_adjacency(A)
    evals = torch.linalg.eigvalsh(L)
    spectral_gap = evals[1] if evals.numel() > 1 else torch.tensor(0.0, dtype=A.dtype, device=A.device)
    comps = _connected_components_count(A_bin)

    return torch.stack(
        [
            deg.mean(),
            deg.std(unbiased=False),
            deg.max(),
            density,
            num_edges,
            triangles,
            tri_density,
            avg_clustering,
            spectral_gap,
            torch.tensor(float(comps == 1), dtype=A.dtype, device=A.device),
        ]
    )


def batch_graph_statistics(chart: ReducedLaplacianChart, A_batch: torch.Tensor) -> torch.Tensor:
    return torch.stack([graph_statistics_vector(chart, A) for A in A_batch], dim=0)


def rbf_mmd(X: torch.Tensor, Y: torch.Tensor, sigma: float | None = None) -> float:
    X = X.to(torch.float64)
    Y = Y.to(torch.float64)
    if sigma is None:
        Z = torch.cat([X, Y], dim=0)
        pdist = torch.cdist(Z, Z, p=2)
        sigma = float(torch.median(pdist[pdist > 0]).item()) if torch.any(pdist > 0) else 1.0
    sigma = max(float(sigma), 1e-6)

    def k(A, B):
        d2 = torch.cdist(A, B, p=2) ** 2
        return torch.exp(-d2 / (2.0 * sigma * sigma))

    Kxx = k(X, X)
    Kyy = k(Y, Y)
    Kxy = k(X, Y)
    n = X.shape[0]
    m = Y.shape[0]
    # Biased estimator is stable for small sample counts.
    mmd2 = Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean()
    return float(mmd2.item())


def spectral_wasserstein_1d(chart: ReducedLaplacianChart, A_gen: torch.Tensor, A_ref: torch.Tensor) -> float:
    Lg = chart.laplacian_from_adjacency(A_gen)
    Lr = chart.laplacian_from_adjacency(A_ref)
    eg = torch.linalg.eigvalsh(Lg)
    er = torch.linalg.eigvalsh(Lr)
    return float(torch.mean(torch.abs(torch.sort(eg).values - torch.sort(er).values)).item())


def _hash_edges(chart: ReducedLaplacianChart, A: torch.Tensor) -> bytes:
    e = chart.edge_vector(A).to(torch.int8).cpu().numpy().tobytes()
    return e


def uniqueness_novelty(
    chart: ReducedLaplacianChart,
    generated: torch.Tensor,
    reference: torch.Tensor,
) -> Dict[str, float]:
    gen_hashes = [_hash_edges(chart, A) for A in generated]
    ref_hashes = {_hash_edges(chart, A) for A in reference}
    unique_hashes = set(gen_hashes)
    novelty_count = sum(h not in ref_hashes for h in gen_hashes)
    return {
        "uniqueness_rate": len(unique_hashes) / max(len(gen_hashes), 1),
        "novelty_rate": novelty_count / max(len(gen_hashes), 1),
    }


def continuous_validity_metrics(
    mirror: DegreeBarrierMirrorMap,
    S_batch: torch.Tensor,
    valency_batch: torch.Tensor,
) -> Dict[str, float]:
    min_eigs: List[float] = []
    min_slacks: List[float] = []
    valid = 0
    for S, v in zip(S_batch, valency_batch):
        evals = torch.linalg.eigvalsh(0.5 * (S + S.T))
        slack = mirror.slack(S, v)
        min_eig = float(evals.min().item())
        min_slack = float(slack.min().item())
        min_eigs.append(min_eig)
        min_slacks.append(min_slack)
        valid += int(min_eig > mirror.config.min_eig_tol and min_slack > mirror.config.slack_tol)
    return {
        "continuous_valid_rate": valid / max(len(min_eigs), 1),
        "continuous_min_eig_mean": float(sum(min_eigs) / max(len(min_eigs), 1)),
        "continuous_min_slack_mean": float(sum(min_slacks) / max(len(min_slacks), 1)),
        "continuous_min_eig_worst": float(min(min_eigs) if min_eigs else 0.0),
        "continuous_min_slack_worst": float(min(min_slacks) if min_slacks else 0.0),
    }
