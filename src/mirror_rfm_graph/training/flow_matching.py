from __future__ import annotations

from typing import Dict

import torch


def flow_matching_loss(
    model,
    z1: torch.Tensor,
    valency: torch.Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Standard Euclidean flow matching on straight-line paths in dual space."""
    batch_size = z1.shape[0]
    device = z1.device
    dtype = z1.dtype
    gen = generator if (generator is not None and device.type == "cpu") else None
    z0 = torch.randn(z1.shape, device=device, dtype=dtype, generator=gen)
    t = torch.rand(batch_size, device=device, dtype=dtype, generator=gen)
    zt = (1.0 - t[:, None]) * z0 + t[:, None] * z1
    target = z1 - z0
    pred = model(zt, t, valency)
    loss = torch.mean((pred - target) ** 2)
    return loss, {
        "loss": float(loss.detach().cpu().item()),
        "t_mean": float(t.mean().detach().cpu().item()),
        "target_norm": float(target.norm(dim=-1).mean().detach().cpu().item()),
        "pred_norm": float(pred.norm(dim=-1).mean().detach().cpu().item()),
    }


@torch.no_grad()
def sample_dual_endpoint(
    model,
    *,
    num_samples: int,
    z_dim: int,
    valency: torch.Tensor,
    num_steps: int = 200,
    generator: torch.Generator | None = None,
    method: str = "heun",
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if device is None:
        device = next(model.parameters()).device
    else:
        device = torch.device(device)
    if dtype is None:
        dtype = next(model.parameters()).dtype

    gen = generator if (generator is not None and device.type == "cpu") else None
    z = torch.randn((num_samples, z_dim), device=device, dtype=dtype, generator=gen)
    if valency.ndim == 1:
        v = valency[None, :].repeat(num_samples, 1).to(device=device, dtype=dtype)
    else:
        v = valency.to(device=device, dtype=dtype)
        if v.shape[0] != num_samples:
            raise ValueError("valency batch size does not match num_samples")

    h = 1.0 / num_steps
    for k in range(num_steps):
        t_k = torch.full((num_samples,), k * h, device=device, dtype=dtype)
        v1 = model(z, t_k, v)
        if method == "euler" or k == num_steps - 1:
            z = z + h * v1
            continue
        z_e = z + h * v1
        t_next = torch.full((num_samples,), (k + 1) * h, device=device, dtype=dtype)
        v2 = model(z_e, t_next, v)
        z = z + 0.5 * h * (v1 + v2)
    return z
