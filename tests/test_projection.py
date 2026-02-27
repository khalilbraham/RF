import torch

from mirror_rfm_graph.geometry import ReducedLaplacianChart
from mirror_rfm_graph.projection import ProjectionConfig, project_laplacian_to_adjacency


def test_projection_enforces_degree_bounds():
    chart = ReducedLaplacianChart(n_nodes=7, dtype=torch.float64)
    valency = torch.full((7,), 3.0, dtype=chart.dtype)

    # Continuous weighted adjacency that may exceed capacities.
    A = torch.rand(7, 7, dtype=chart.dtype)
    A = 0.5 * (A + A.T)
    A = A - torch.diag(torch.diagonal(A))
    L = chart.laplacian_from_adjacency(A)

    proj = project_laplacian_to_adjacency(
        chart,
        L,
        valency,
        ProjectionConfig(temperature=0.2, sinkhorn_iters=50, hard_threshold=0.4),
    )
    A_hard = proj.A_hard
    deg = A_hard.sum(dim=-1)
    assert torch.all(deg <= valency + 1e-8)
    assert torch.allclose(A_hard, A_hard.T, atol=1e-10)
    assert torch.allclose(torch.diagonal(A_hard), torch.zeros(7, dtype=chart.dtype))
