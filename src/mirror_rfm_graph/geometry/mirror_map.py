from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from .laplacian import ReducedLaplacianChart


@dataclass
class MirrorMapConfig:
    mu_logdet: float = 1.0
    degree_margin: float = 0.0
    min_eig_tol: float = 1e-10
    slack_tol: float = 1e-10
    newton_tol: float = 1e-8
    newton_max_iters: int = 50
    line_search_shrink: float = 0.5
    line_search_c1: float = 1e-4
    line_search_max_steps: int = 30
    hessian_damping: float = 1e-9


class DegreeBarrierMirrorMap:
    """Legendre barrier mirror map on the reduced Laplacian chart.

    Domain:
      S in SPD(d)
      deg_i(S) = [Q S Q^T]_{ii} < v_i + margin
    Potential:
      Phi(S) = -mu log det(S) - sum_i log(v_i + margin - deg_i(S))
    """

    def __init__(self, chart: ReducedLaplacianChart, config: Optional[MirrorMapConfig] = None):
        self.chart = chart
        self.config = config or MirrorMapConfig()
        self._basis = chart.symmetric_basis()

    @property
    def dim(self) -> int:
        return self.chart.dim

    @property
    def svec_dim(self) -> int:
        return self.chart.svec_dim

    def _coerce_valency(self, valency: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        v = torch.as_tensor(valency, dtype=dtype, device=device)
        if v.ndim != 1 or v.shape[0] != self.chart.n_nodes:
            raise ValueError(
                f"valency must have shape ({self.chart.n_nodes},), got {tuple(v.shape)}"
            )
        return v

    def degrees(self, S: torch.Tensor) -> torch.Tensor:
        return self.chart.degree_vector_from_reduced(S)

    def slack(self, S: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        v = self._coerce_valency(valency, dtype=S.dtype, device=S.device)
        return v + self.config.degree_margin - self.degrees(S)

    def domain_ok(self, S: torch.Tensor, valency: torch.Tensor) -> Tuple[bool, Dict[str, float]]:
        S = 0.5 * (S + S.T)
        evals = torch.linalg.eigvalsh(S)
        slack = self.slack(S, valency)
        min_eig = evals.min().item()
        min_slack = slack.min().item()
        ok = min_eig > self.config.min_eig_tol and min_slack > self.config.slack_tol
        return ok, {"min_eig": min_eig, "min_slack": min_slack}

    def potential(self, S: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        S = 0.5 * (S + S.T)
        v = self._coerce_valency(valency, dtype=S.dtype, device=S.device)
        sign, logabsdet = torch.linalg.slogdet(S)
        if float(sign.item()) <= 0.0:
            raise ValueError("S is not SPD; potential undefined.")
        slack = v + self.config.degree_margin - self.degrees(S)
        if bool(torch.any(slack <= 0).item()):
            raise ValueError("Degree constraint violated; potential undefined.")
        return -self.config.mu_logdet * logabsdet - torch.log(slack).sum()

    def gradient(self, S: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        S = 0.5 * (S + S.T)
        v = self._coerce_valency(valency, dtype=S.dtype, device=S.device)
        Sinv = torch.linalg.inv(S)
        slack = v + self.config.degree_margin - self.degrees(S)
        if bool(torch.any(slack <= 0).item()):
            raise ValueError("Degree constraint violated; gradient undefined.")
        degree_term = (self.chart.row_quadratics().to(S) / slack[:, None, None]).sum(dim=0)
        grad = degree_term - self.config.mu_logdet * Sinv
        return 0.5 * (grad + grad.T)

    def dualize(self, S: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        return self.chart.svec(self.gradient(S, valency))

    def hessian_apply(self, S: torch.Tensor, valency: torch.Tensor, Delta: torch.Tensor) -> torch.Tensor:
        S = 0.5 * (S + S.T)
        Delta = 0.5 * (Delta + Delta.T)
        v = self._coerce_valency(valency, dtype=S.dtype, device=S.device)
        Sinv = torch.linalg.inv(S)
        slack = v + self.config.degree_margin - self.degrees(S)
        if bool(torch.any(slack <= 0).item()):
            raise ValueError("Degree constraint violated; Hessian undefined.")
        logdet_term = self.config.mu_logdet * (Sinv @ Delta @ Sinv)
        A = self.chart.row_quadratics().to(S)
        coeff = torch.einsum("nij,ij->n", A, Delta) / (slack**2)
        degree_term = (coeff[:, None, None] * A).sum(dim=0)
        out = logdet_term + degree_term
        return 0.5 * (out + out.T)

    def hessian_svec_matrix(self, S: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        A = self.chart.row_quadratics().to(S)
        slack = self.slack(S, valency)
        if bool(torch.any(slack <= 0).item()):
            raise ValueError("Degree constraint violated; Hessian undefined.")
        a_vecs = torch.stack([self.chart.svec(a_i) for a_i in A], dim=0)
        degree_h = torch.einsum("ni,nj,n->ij", a_vecs, a_vecs, 1.0 / (slack**2))

        def logdet_op(Delta: torch.Tensor) -> torch.Tensor:
            Sinv = torch.linalg.inv(S)
            return self.config.mu_logdet * (Sinv @ Delta @ Sinv)

        logdet_h = self.chart.operator_to_svec_matrix(logdet_op).to(S)
        H = logdet_h + degree_h.to(S)
        H = 0.5 * (H + H.T)
        H = H + self.config.hessian_damping * torch.eye(H.shape[0], dtype=H.dtype, device=H.device)
        return H

    def inverse_objective(self, S: torch.Tensor, Z: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        return self.potential(S, valency) - self.chart.frobenius_inner(Z, S)

    def _safe_init(self, Z: torch.Tensor, valency: torch.Tensor) -> torch.Tensor:
        v = self._coerce_valency(valency, dtype=Z.dtype, device=Z.device)
        S = self.chart.safe_isotropic_reduced(v, margin=self.config.degree_margin, fraction=0.5).to(Z)
        # Use a single spectral scaling from the dual trace to reduce Newton steps.
        trace_z = torch.trace(Z)
        if torch.isfinite(trace_z):
            scale = torch.exp(torch.clamp(-trace_z / (self.dim + 1e-9), min=-3.0, max=3.0))
            S = S * scale
        ok, _ = self.domain_ok(S, v)
        if ok:
            return S
        return self.chart.safe_isotropic_reduced(v, margin=self.config.degree_margin, fraction=0.25).to(Z)

    def inverse_dual(
        self,
        z: torch.Tensor,
        valency: torch.Tensor,
        init_S: Optional[torch.Tensor] = None,
        return_info: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, Dict[str, float]]:
        """Solve grad Phi(S) = smat(z) via damped Newton."""
        Z = self.chart.smat(z.to(dtype=self.chart.dtype, device=self.chart.device))
        Z = 0.5 * (Z + Z.T)
        v = self._coerce_valency(valency, dtype=Z.dtype, device=Z.device)
        S = (0.5 * (init_S + init_S.T) if init_S is not None else self._safe_init(Z, v)).clone()

        info: Dict[str, float] = {"n_iter": 0.0, "converged": 0.0, "grad_norm": float("inf")}
        for it in range(self.config.newton_max_iters):
            grad_res = self.gradient(S, v) - Z
            g = self.chart.svec(grad_res)
            g_norm = torch.linalg.norm(g).item()
            info.update({"n_iter": float(it), "grad_norm": g_norm})
            if g_norm < self.config.newton_tol:
                info["converged"] = 1.0
                break

            H = self.hessian_svec_matrix(S, v)
            try:
                delta_vec = torch.linalg.solve(H, -g)
            except RuntimeError:
                delta_vec = torch.linalg.lstsq(H, -g.unsqueeze(-1)).solution.squeeze(-1)
            Delta = self.chart.smat(delta_vec)

            f0 = self.inverse_objective(S, Z, v)
            directional = self.chart.frobenius_inner(grad_res, Delta)

            step = 1.0
            accepted = False
            for _ in range(self.config.line_search_max_steps):
                S_new = 0.5 * (S + step * Delta + (S + step * Delta).T)
                ok, _diag = self.domain_ok(S_new, v)
                if not ok:
                    step *= self.config.line_search_shrink
                    continue
                f_new = self.inverse_objective(S_new, Z, v)
                if f_new <= f0 + self.config.line_search_c1 * step * directional:
                    S = S_new
                    accepted = True
                    break
                step *= self.config.line_search_shrink

            if not accepted:
                # Very conservative fallback step in gradient direction preserves domain more easily.
                Delta_fallback = self.chart.smat(-g)
                step = 1e-3
                for _ in range(self.config.line_search_max_steps):
                    S_new = 0.5 * (S + step * Delta_fallback + (S + step * Delta_fallback).T)
                    ok, _diag = self.domain_ok(S_new, v)
                    if ok:
                        S = S_new
                        accepted = True
                        break
                    step *= self.config.line_search_shrink
                if not accepted:
                    raise RuntimeError("Mirror inverse Newton line search failed to find an interior step.")

        else:
            info["n_iter"] = float(self.config.newton_max_iters)

        if return_info:
            return S, info
        return S

    def batch_dualize(self, S_batch: torch.Tensor, valency_batch: torch.Tensor) -> torch.Tensor:
        zs = []
        for S, v in zip(S_batch, valency_batch):
            zs.append(self.dualize(S, v))
        return torch.stack(zs, dim=0)

    def batch_inverse_dual(
        self, z_batch: torch.Tensor, valency_batch: torch.Tensor, return_info: bool = False
    ):
        Ss = []
        infos = []
        for z, v in zip(z_batch, valency_batch):
            out = self.inverse_dual(z, v, return_info=return_info)
            if return_info:
                S, info = out
                Ss.append(S)
                infos.append(info)
            else:
                Ss.append(out)
        S_batch = torch.stack(Ss, dim=0)
        if return_info:
            return S_batch, infos
        return S_batch
