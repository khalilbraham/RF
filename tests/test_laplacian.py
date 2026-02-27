import torch

from mirror_rfm_graph.geometry import ReducedLaplacianChart


def test_svec_smat_roundtrip():
    chart = ReducedLaplacianChart(n_nodes=6)
    S = torch.randn(chart.dim, chart.dim, dtype=chart.dtype)
    S = 0.5 * (S + S.T)
    z = chart.svec(S)
    S_rt = chart.smat(z)
    assert torch.allclose(S, S_rt, atol=1e-10, rtol=1e-10)


def test_laplacian_reduced_roundtrip():
    chart = ReducedLaplacianChart(n_nodes=5)
    A = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=chart.dtype,
    )
    L = chart.laplacian_from_adjacency(A)
    S = chart.reduced_from_laplacian(L)
    L_rt = chart.laplacian_from_reduced(S)
    assert torch.allclose(L, L_rt, atol=1e-9, rtol=1e-9)
