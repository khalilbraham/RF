from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset

from ..geometry.laplacian import ReducedLaplacianChart
from ..geometry.mirror_map import DegreeBarrierMirrorMap


@dataclass
class SyntheticGraphDatasetConfig:
    n_graphs: int = 2000
    n_nodes: int = 8
    max_valency: int = 4
    reserve_capacity: int = 1
    extra_edge_prob: float = 0.25
    seed: int = 0
    train_frac: float = 0.8
    val_frac: float = 0.1
    max_attempts_per_graph: int = 200


class TensorGraphDataset(Dataset):
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self.tensors = tensors
        lengths = {k: v.shape[0] for k, v in tensors.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"Inconsistent dataset lengths: {lengths}")
        self.length = next(iter(lengths.values()))

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {k: v[idx] for k, v in self.tensors.items()}


@dataclass
class SyntheticDatasetBundle:
    train: TensorGraphDataset
    val: TensorGraphDataset
    test: TensorGraphDataset
    raw: Dict[str, torch.Tensor]
    config: SyntheticGraphDatasetConfig


def _is_connected_binary_adj(A: torch.Tensor) -> bool:
    n = A.shape[0]
    seen = torch.zeros(n, dtype=torch.bool)
    stack = [0]
    seen[0] = True
    while stack:
        i = stack.pop()
        nbrs = torch.where(A[i] > 0.5)[0].tolist()
        for j in nbrs:
            if not seen[j]:
                seen[j] = True
                stack.append(j)
    return bool(seen.all().item())


def _sample_connected_bounded_graph(
    n_nodes: int,
    valency: torch.Tensor,
    extra_edge_prob: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Sample a simple connected graph with degree <= valency.

    Construction:
    1) random Hamiltonian path (guarantees connectedness),
    2) random extra edges added under residual capacity.
    """
    if torch.any(valency < 2):
        raise ValueError("This synthetic generator requires all valencies >= 2.")
    A = torch.zeros(n_nodes, n_nodes, dtype=torch.float64)
    perm = torch.randperm(n_nodes, generator=generator)
    deg = torch.zeros(n_nodes, dtype=torch.float64)

    # Spanning path
    for k in range(n_nodes - 1):
        i = int(perm[k].item())
        j = int(perm[k + 1].item())
        if deg[i] + 1 > valency[i] or deg[j] + 1 > valency[j]:
            raise RuntimeError("Path construction failed under degree bounds.")
        A[i, j] = 1.0
        A[j, i] = 1.0
        deg[i] += 1
        deg[j] += 1

    # Add random extra edges while respecting capacities.
    i_idx, j_idx = torch.triu_indices(n_nodes, n_nodes, offset=1)
    order = torch.randperm(i_idx.shape[0], generator=generator)
    for idx in order.tolist():
        i = int(i_idx[idx].item())
        j = int(j_idx[idx].item())
        if A[i, j] > 0:
            continue
        if torch.rand((), generator=generator).item() > extra_edge_prob:
            continue
        if deg[i] + 1 <= valency[i] and deg[j] + 1 <= valency[j]:
            A[i, j] = 1.0
            A[j, i] = 1.0
            deg[i] += 1
            deg[j] += 1

    if not _is_connected_binary_adj(A):
        raise RuntimeError("Generated graph is not connected.")
    return A


def _split_indices(n: int, train_frac: float, val_frac: float) -> Tuple[slice, slice, slice]:
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_test = n - n_train - n_val
    if min(n_train, n_val, n_test) <= 0:
        raise ValueError("Invalid split sizes; need positive train/val/test counts.")
    return slice(0, n_train), slice(n_train, n_train + n_val), slice(n_train + n_val, n)


def build_synthetic_dataset(
    config: SyntheticGraphDatasetConfig,
    chart: ReducedLaplacianChart,
    mirror: DegreeBarrierMirrorMap,
) -> SyntheticDatasetBundle:
    if chart.n_nodes != config.n_nodes:
        raise ValueError("Chart n_nodes and dataset config n_nodes must match.")
    if config.max_valency - config.reserve_capacity < 2:
        raise ValueError("Need max_valency - reserve_capacity >= 2 for connected path generator.")

    g = torch.Generator(device="cpu")
    g.manual_seed(config.seed)

    valency = torch.full((config.n_nodes,), float(config.max_valency), dtype=torch.float64)
    generation_cap = torch.full(
        (config.n_nodes,), float(config.max_valency - config.reserve_capacity), dtype=torch.float64
    )

    As: List[torch.Tensor] = []
    Ls: List[torch.Tensor] = []
    Ss: List[torch.Tensor] = []
    zs: List[torch.Tensor] = []
    failures = 0

    while len(As) < config.n_graphs:
        try:
            A = _sample_connected_bounded_graph(
                config.n_nodes, generation_cap, config.extra_edge_prob, generator=g
            )
            L = chart.laplacian_from_adjacency(A.to(chart.dtype).to(chart.device)).cpu()
            S = chart.reduced_from_laplacian(L.to(chart.device)).cpu()
            ok, diag = mirror.domain_ok(S.to(chart.device), valency.to(chart.device))
            if not ok:
                failures += 1
                if failures > config.max_attempts_per_graph * config.n_graphs:
                    raise RuntimeError(
                        f"Too many invalid interior samples. Last diagnostics: {diag}. "
                        "Increase reserve_capacity or degree_margin."
                    )
                continue
            z = mirror.dualize(S.to(chart.device), valency.to(chart.device)).cpu()
            As.append(A)
            Ls.append(L.cpu())
            Ss.append(S.cpu())
            zs.append(z)
        except RuntimeError:
            failures += 1
            if failures > config.max_attempts_per_graph * config.n_graphs:
                raise

    A_all = torch.stack(As, dim=0)
    L_all = torch.stack(Ls, dim=0)
    S_all = torch.stack(Ss, dim=0)
    z_all = torch.stack(zs, dim=0)
    v_all = valency.repeat(config.n_graphs, 1)

    perm = torch.randperm(config.n_graphs, generator=g)
    A_all = A_all[perm]
    L_all = L_all[perm]
    S_all = S_all[perm]
    z_all = z_all[perm]
    v_all = v_all[perm]

    sl_train, sl_val, sl_test = _split_indices(config.n_graphs, config.train_frac, config.val_frac)
    raw = {"A": A_all, "L": L_all, "S": S_all, "z": z_all, "valency": v_all}

    def make_split(sl: slice) -> TensorGraphDataset:
        tensors = {k: v[sl].clone() for k, v in raw.items()}
        return TensorGraphDataset(tensors)

    return SyntheticDatasetBundle(
        train=make_split(sl_train),
        val=make_split(sl_val),
        test=make_split(sl_test),
        raw=raw,
        config=config,
    )
