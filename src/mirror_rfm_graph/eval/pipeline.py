from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Optional

import torch

from ..geometry.laplacian import ReducedLaplacianChart
from ..geometry.mirror_map import DegreeBarrierMirrorMap
from ..projection.sinkhorn_rounding import ProjectionConfig, project_laplacian_to_adjacency
from ..training.flow_matching import sample_dual_endpoint
from .metrics import (
    batch_graph_statistics,
    continuous_validity_metrics,
    rbf_mmd,
    spectral_wasserstein_1d,
    uniqueness_novelty,
)


@dataclass
class EvaluationConfig:
    num_samples: int = 256
    ode_steps: int = 200
    ode_method: str = "heun"
    projection: ProjectionConfig = field(default_factory=ProjectionConfig)
    device: str = "cpu"


@torch.no_grad()
def evaluate_generator(
    model,
    *,
    chart: ReducedLaplacianChart,
    mirror: DegreeBarrierMirrorMap,
    valency: torch.Tensor,
    reference_graphs: torch.Tensor,
    config: EvaluationConfig,
    generator: torch.Generator | None = None,
    return_samples: bool = False,
) -> Dict[str, object]:
    device = torch.device(config.device)
    model = model.to(device)
    model.eval()

    z = sample_dual_endpoint(
        model,
        num_samples=config.num_samples,
        z_dim=chart.svec_dim,
        valency=valency.to(device),
        num_steps=config.ode_steps,
        method=config.ode_method,
        device=device,
        dtype=next(model.parameters()).dtype,
        generator=generator,
    )

    S_batch, inverse_infos = mirror.batch_inverse_dual(
        z.to(chart.device, dtype=chart.dtype),
        valency.to(chart.device, dtype=chart.dtype).repeat(config.num_samples, 1),
        return_info=True,
    )
    L_cont_batch = chart.laplacian_from_reduced(S_batch)

    projected_As = []
    projection_metrics = []
    for S, L in zip(S_batch, L_cont_batch):
        result = project_laplacian_to_adjacency(chart, L, valency.to(chart.device), config.projection)
        projected_As.append(result.A_hard.cpu())
        projection_metrics.append(result.metrics)
    A_gen = torch.stack(projected_As, dim=0)

    ref = reference_graphs[: config.num_samples].to(A_gen)
    if ref.shape[0] < A_gen.shape[0]:
        # Tile references for pairwise spectral comparison if needed.
        reps = (A_gen.shape[0] + ref.shape[0] - 1) // ref.shape[0]
        ref = ref.repeat(reps, 1, 1)[: A_gen.shape[0]]

    cont_metrics = continuous_validity_metrics(
        mirror, S_batch.cpu(), valency.cpu().repeat(config.num_samples, 1)
    )

    gen_stats = batch_graph_statistics(chart, A_gen.to(chart.device, dtype=chart.dtype)).cpu()
    ref_stats = batch_graph_statistics(chart, ref.to(chart.device, dtype=chart.dtype)).cpu()
    mmd = rbf_mmd(gen_stats, ref_stats)

    pair_spectral = [
        spectral_wasserstein_1d(chart, A_g.to(chart.device, dtype=chart.dtype), A_r.to(chart.device, dtype=chart.dtype))
        for A_g, A_r in zip(A_gen, ref)
    ]
    uniq_nov = uniqueness_novelty(chart, A_gen, reference_graphs.cpu())

    projection_agg = {}
    if projection_metrics:
        keys = projection_metrics[0].keys()
        for k in keys:
            vals = [float(m[k]) for m in projection_metrics]
            projection_agg[f"projection/{k}_mean"] = float(sum(vals) / len(vals))
            projection_agg[f"projection/{k}_worst"] = float(max(vals))

    inverse_conv = {
        "mirror_inverse_converged_rate": float(
            sum(int(info.get("converged", 0.0) > 0.5) for info in inverse_infos) / max(len(inverse_infos), 1)
        ),
        "mirror_inverse_grad_norm_mean": float(
            sum(float(info.get("grad_norm", 0.0)) for info in inverse_infos) / max(len(inverse_infos), 1)
        ),
        "mirror_inverse_iters_mean": float(
            sum(float(info.get("n_iter", 0.0)) for info in inverse_infos) / max(len(inverse_infos), 1)
        ),
    }

    degree = A_gen.sum(dim=-1)
    hard_valid = (degree <= valency[None, :].to(degree)).all(dim=-1)
    results: Dict[str, object] = {
        "config": {
            "num_samples": config.num_samples,
            "ode_steps": config.ode_steps,
            "ode_method": config.ode_method,
            "projection": asdict(config.projection),
            "device": config.device,
        },
        "hard_validity_rate": float(hard_valid.to(torch.float64).mean().item()),
        "connected_rate": float(
            gen_stats[:, -1].to(torch.float64).mean().item()
        ),  # last stat is connected indicator
        "graph_stats_mmd_rbf": float(mmd),
        "pairwise_spectral_wasserstein_mean": float(sum(pair_spectral) / max(len(pair_spectral), 1)),
    }
    results.update(cont_metrics)
    results.update(uniq_nov)
    results.update(inverse_conv)
    results.update(projection_agg)

    # Include mean generated statistics for inspection.
    stat_names = [
        "degree_mean",
        "degree_std",
        "degree_max",
        "density",
        "num_edges",
        "triangles",
        "triangle_density",
        "avg_clustering",
        "spectral_gap",
        "connected",
    ]
    for idx, name in enumerate(stat_names):
        results[f"gen/{name}_mean"] = float(gen_stats[:, idx].mean().item())
        results[f"ref/{name}_mean"] = float(ref_stats[:, idx].mean().item())

    if return_samples:
        results["samples"] = {
            "z": z.detach().cpu(),
            "S": S_batch.detach().cpu(),
            "L_cont": L_cont_batch.detach().cpu(),
            "A": A_gen.detach().cpu(),
        }
    return results
