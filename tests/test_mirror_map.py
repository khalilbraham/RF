import torch

from mirror_rfm_graph.geometry import DegreeBarrierMirrorMap, MirrorMapConfig, ReducedLaplacianChart


def test_mirror_map_inverse_roundtrip():
    chart = ReducedLaplacianChart(n_nodes=6, dtype=torch.float64)
    mirror = DegreeBarrierMirrorMap(chart, MirrorMapConfig(mu_logdet=0.5, degree_margin=0.0))
    valency = torch.full((chart.n_nodes,), 4.0, dtype=chart.dtype)
    S0 = chart.safe_isotropic_reduced(valency, fraction=0.3)
    # Add a small symmetric perturbation while staying in the interior.
    E = torch.randn(chart.dim, chart.dim, dtype=chart.dtype) * 0.01
    E = 0.5 * (E + E.T)
    S = S0 + E + 0.1 * torch.eye(chart.dim, dtype=chart.dtype)
    ok, _ = mirror.domain_ok(S, valency)
    assert ok

    z = mirror.dualize(S, valency)
    S_inv, info = mirror.inverse_dual(z, valency, return_info=True)
    assert info["converged"] > 0.5
    assert torch.allclose(S, S_inv, atol=1e-6, rtol=1e-5)
