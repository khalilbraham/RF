#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirror_rfm_graph.projection import ProjectionConfig, project_laplacian_to_adjacency
from mirror_rfm_graph.training.flow_matching import sample_dual_endpoint
from mirror_rfm_graph.utils import build_chart_mirror_model_from_checkpoint, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sample graphs from a trained mirror flow matching checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num-samples", type=int, default=128)
    p.add_argument("--ode-steps", type=int, default=200)
    p.add_argument("--ode-method", type=str, default="heun", choices=["heun", "euler"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--output", type=str, default=None, help="Output .pt file (defaults next to checkpoint)")
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--sinkhorn-iters", type=int, default=80)
    p.add_argument("--hard-threshold", type=float, default=0.5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    chart, mirror, model = build_chart_mirror_model_from_checkpoint(ckpt, device=args.device)
    valency = ckpt["datasets"]["train"]["valency"][0].to(torch.float64)

    g = torch.Generator(device="cpu")
    z = sample_dual_endpoint(
        model,
        num_samples=args.num_samples,
        z_dim=chart.svec_dim,
        valency=valency,
        num_steps=args.ode_steps,
        method=args.ode_method,
        device=args.device,
        dtype=next(model.parameters()).dtype,
        generator=g,
    )
    S_batch, infos = mirror.batch_inverse_dual(
        z.to(chart.device, dtype=chart.dtype),
        valency.to(chart.device).repeat(args.num_samples, 1),
        return_info=True,
    )
    L_cont_batch = chart.laplacian_from_reduced(S_batch)

    proj_cfg = ProjectionConfig(
        temperature=args.temperature,
        sinkhorn_iters=args.sinkhorn_iters,
        hard_threshold=args.hard_threshold,
    )
    A_list = []
    proj_metrics = []
    for L in L_cont_batch:
        proj = project_laplacian_to_adjacency(chart, L, valency.to(chart.device), proj_cfg)
        A_list.append(proj.A_hard.cpu())
        proj_metrics.append(proj.metrics)
    A_batch = torch.stack(A_list, dim=0)

    conv_rate = sum(int(info.get("converged", 0.0) > 0.5) for info in infos) / max(len(infos), 1)
    deg = A_batch.sum(dim=-1)
    hard_valid = (deg <= valency[None, :]).all(dim=-1).to(torch.float64).mean().item()
    summary = {
        "num_samples": args.num_samples,
        "hard_validity_rate": float(hard_valid),
        "mirror_inverse_converged_rate": float(conv_rate),
        "mean_edges": float((A_batch.sum(dim=(-1, -2)) / 2.0).mean().item()),
    }

    out_path = Path(args.output) if args.output else Path(args.checkpoint).with_name("samples.pt")
    out_payload = {
        "A": A_batch,
        "z": z.detach().cpu(),
        "S": S_batch.detach().cpu(),
        "L_cont": L_cont_batch.detach().cpu(),
        "valency": valency.detach().cpu(),
        "inverse_infos": infos,
        "projection_metrics": proj_metrics,
        "summary": summary,
    }
    torch.save(out_payload, out_path)
    print(json.dumps({"saved_to": str(out_path), **summary}, indent=2))


if __name__ == "__main__":
    main()
