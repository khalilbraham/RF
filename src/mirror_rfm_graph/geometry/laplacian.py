from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch


def _ones_orthogonal_basis(n_nodes: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return Q in R^{N x (N-1)} with orthonormal columns spanning 1^perp."""
    if n_nodes < 2:
        raise ValueError("n_nodes must be >= 2")
    # Full-rank spanning set of 1^perp: e_i - e_N, i = 1..N-1.
    B = torch.zeros(n_nodes, n_nodes - 1, dtype=dtype, device=device)
    B[:-1, :] = torch.eye(n_nodes - 1, dtype=dtype, device=device)
    B[-1, :] = -1.0
    Q, _ = torch.linalg.qr(B)
    Q = Q[:, : n_nodes - 1]
    # Remove residual numerical mean drift and re-orthogonalize.
    Q = Q - Q.mean(dim=0, keepdim=True)
    Q, _ = torch.linalg.qr(Q)
    return Q[:, : n_nodes - 1]


@dataclass
class ReducedLaplacianChart:
    """Gauge-fixed chart for connected graph Laplacians.

    Every connected Laplacian L with L 1 = 0 is represented uniquely by
    S = Q^T L Q in SPD(N-1), where columns of Q span 1^perp.
    """

    n_nodes: int
    dtype: torch.dtype = torch.float64
    device: torch.device = torch.device("cpu")

    def __post_init__(self) -> None:
        self.Q = _ones_orthogonal_basis(self.n_nodes, self.dtype, self.device)
        self._tril_i, self._tril_j = torch.tril_indices(
            self.n_nodes - 1, self.n_nodes - 1, offset=0, device=self.device
        )
        self._offdiag_mask = self._tril_i != self._tril_j
        self.svec_dim = (self.n_nodes - 1) * self.n_nodes // 2
        self._svec_basis = self._build_svec_basis()
        self._row_quadratics = self._build_row_quadratics()

    def to(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> "ReducedLaplacianChart":
        device = torch.device(device) if device is not None else self.device
        dtype = dtype if dtype is not None else self.dtype
        return ReducedLaplacianChart(self.n_nodes, dtype=dtype, device=device)

    @property
    def dim(self) -> int:
        return self.n_nodes - 1

    def _build_svec_basis(self) -> torch.Tensor:
        """Return the coordinate basis matching svec/smat ordering."""
        d = self.svec_dim
        eye = torch.eye(d, dtype=self.dtype, device=self.device)
        basis = [self.smat(eye[k]) for k in range(d)]
        return torch.stack(basis, dim=0)

    def _build_row_quadratics(self) -> torch.Tensor:
        """A_i = q_i q_i^T s.t. degree_i = tr(A_i S). Shape: [N, d, d]."""
        rows = self.Q
        return torch.einsum("ni,nj->nij", rows, rows)

    def svec(self, S: torch.Tensor) -> torch.Tensor:
        """Vectorize a symmetric matrix with sqrt(2) off-diagonal scaling."""
        d = self.dim
        if S.shape[-2:] != (d, d):
            raise ValueError(f"Expected matrix shape (...,{d},{d}), got {tuple(S.shape)}")
        vals = S[..., self._tril_i, self._tril_j].clone()
        vals[..., self._offdiag_mask] *= 2.0**0.5
        return vals

    def smat(self, z: torch.Tensor) -> torch.Tensor:
        """Inverse of svec."""
        d = self.dim
        if z.shape[-1] != self.svec_dim:
            raise ValueError(f"Expected vector shape (...,{self.svec_dim}), got {tuple(z.shape)}")
        out_shape = z.shape[:-1] + (d, d)
        S = torch.zeros(out_shape, dtype=z.dtype, device=z.device)
        vals = z.clone()
        vals[..., self._offdiag_mask] /= 2.0**0.5
        S[..., self._tril_i, self._tril_j] = vals
        S[..., self._tril_j, self._tril_i] = vals
        return S

    def symmetric_basis(self) -> torch.Tensor:
        return self._svec_basis

    def row_quadratics(self) -> torch.Tensor:
        return self._row_quadratics

    def reduced_from_laplacian(self, L: torch.Tensor) -> torch.Tensor:
        return self.Q.T @ L @ self.Q

    def laplacian_from_reduced(self, S: torch.Tensor) -> torch.Tensor:
        return self.Q @ S @ self.Q.T

    def degree_vector_from_reduced(self, S: torch.Tensor) -> torch.Tensor:
        # degree_i = q_i^T S q_i = tr(A_i S)
        return torch.einsum("nij,...ij->...n", self._row_quadratics.to(S), S)

    def adjacency_from_laplacian(self, L: torch.Tensor, clamp: bool = True) -> torch.Tensor:
        A = -L.clone()
        A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1))
        if clamp:
            A = A.clamp(min=0.0)
        A = 0.5 * (A + A.transpose(-1, -2))
        A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1))
        return A

    def laplacian_from_adjacency(self, A: torch.Tensor) -> torch.Tensor:
        A = 0.5 * (A + A.transpose(-1, -2))
        A = A - torch.diag_embed(torch.diagonal(A, dim1=-2, dim2=-1))
        d = A.sum(dim=-1)
        return torch.diag_embed(d) - A

    def reduced_is_spd(self, S: torch.Tensor, tol: float = 1e-8) -> torch.Tensor:
        evals = torch.linalg.eigvalsh(S)
        return evals.min(dim=-1).values > tol

    def laplacian_diagnostics(self, L: torch.Tensor) -> dict:
        sym_err = (L - L.T).abs().max().item()
        row_sum_err = L.sum(dim=-1).abs().max().item()
        offdiag = L - torch.diag(torch.diagonal(L))
        offdiag_positive_err = offdiag.clamp(min=0.0).max().item()
        degree = torch.diagonal(L)
        return {
            "symmetry_max_abs": sym_err,
            "row_sum_max_abs": row_sum_err,
            "positive_offdiag_max": offdiag_positive_err,
            "degree_min": degree.min().item(),
            "degree_max": degree.max().item(),
        }

    def canonicalize_laplacian(self, L: torch.Tensor) -> torch.Tensor:
        """Project to the affine symmetric zero-row-sum subspace (not PSD cone)."""
        L = 0.5 * (L + L.T)
        row_mean = L.mean(dim=-1, keepdim=True)
        col_mean = L.mean(dim=-2, keepdim=True)
        grand_mean = L.mean()
        return L - row_mean - col_mean + grand_mean

    def spectrum(self, L: torch.Tensor) -> torch.Tensor:
        return torch.linalg.eigvalsh(L)

    def edge_vector(self, A: torch.Tensor) -> torch.Tensor:
        i, j = torch.triu_indices(self.n_nodes, self.n_nodes, offset=1, device=A.device)
        return A[..., i, j]

    def edge_matrix(self, e: torch.Tensor) -> torch.Tensor:
        i, j = torch.triu_indices(self.n_nodes, self.n_nodes, offset=1, device=e.device)
        A = torch.zeros(e.shape[:-1] + (self.n_nodes, self.n_nodes), dtype=e.dtype, device=e.device)
        A[..., i, j] = e
        A[..., j, i] = e
        return A

    def safe_isotropic_reduced(self, valency: torch.Tensor, margin: float = 0.0, fraction: float = 0.5) -> torch.Tensor:
        """Return alpha I strictly inside degree constraints when possible."""
        # degree_i(alpha I) = alpha * ||q_i||^2 = alpha * (N-1)/N
        qnorm2 = (self.Q**2).sum(dim=1)
        upper = ((valency + margin) / qnorm2).min()
        alpha = fraction * upper.clamp(min=1e-4)
        return torch.eye(self.dim, dtype=self.dtype, device=self.device) * alpha

    def frobenius_inner(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return (A * B).sum(dim=(-1, -2))

    def operator_to_svec_matrix(self, fn) -> torch.Tensor:
        """Materialize a symmetric linear operator on Sym(d) in the svec basis."""
        basis = self._svec_basis
        cols = []
        for k in range(basis.shape[0]):
            out = fn(basis[k])
            cols.append(self.svec(out))
        return torch.stack(cols, dim=-1)

    def degree_excess(self, L: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        return torch.diagonal(L, dim1=-2, dim2=-1) - valency

    def is_discrete_simple_graph(self, A: torch.Tensor, valency: torch.Tensor | None = None) -> Tuple[bool, dict]:
        diag_zero = torch.diagonal(A).abs().max().item() < 1e-8
        sym = (A - A.T).abs().max().item() < 1e-8
        entries = torch.unique(A.round())
        binary = all(float(x.item()) in (0.0, 1.0) for x in entries)
        degree = A.sum(dim=-1)
        deg_ok = True if valency is None else bool((degree <= valency + 1e-8).all().item())
        return bool(diag_zero and sym and binary and deg_ok), {
            "diag_zero": diag_zero,
            "symmetric": sym,
            "binary": binary,
            "degree_max": degree.max().item(),
            "deg_ok": deg_ok,
        }
