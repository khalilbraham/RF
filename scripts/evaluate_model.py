#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirror_rfm_graph.eval.pipeline import EvaluationConfig, evaluate_generator
from mirror_rfm_graph.projection import ProjectionConfig
from mirror_rfm_graph.utils import build_chart_mirror_model_from_checkpoint, load_checkpoint


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a trained mirror flow matching checkpoint.")
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--num-samples", type=int, default=256)
    p.add_argument("--ode-steps", type=int, default=200)
    p.add_argument("--ode-method", type=str, default="heun", choices=["heun", "euler"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--temperature", type=float, default=0.25)
    p.add_argument("--sinkhorn-iters", type=int, default=80)
    p.add_argument("--hard-threshold", type=float, default=0.5)
    p.add_argument("--save-json", type=str, default=None)
    p.add_argument("--save-samples", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    if "datasets" not in ckpt or "test" not in ckpt["datasets"]:
        raise KeyError("Checkpoint is missing `datasets.test` tensors required for evaluation.")

    chart, mirror, model = build_chart_mirror_model_from_checkpoint(ckpt, device=args.device)
    valency = ckpt["datasets"]["train"]["valency"][0].to(torch.float64)
    ref_graphs = ckpt["datasets"]["test"]["A"].to(torch.float64)

    cfg = EvaluationConfig(
        num_samples=args.num_samples,
        ode_steps=args.ode_steps,
        ode_method=args.ode_method,
        projection=ProjectionConfig(
            temperature=args.temperature,
            sinkhorn_iters=args.sinkhorn_iters,
            hard_threshold=args.hard_threshold,
        ),
        device=args.device,
    )
    res = evaluate_generator(
        model,
        chart=chart,
        mirror=mirror,
        valency=valency,
        reference_graphs=ref_graphs,
        config=cfg,
        return_samples=args.save_samples,
    )

    save_json = Path(args.save_json) if args.save_json else Path(args.checkpoint).with_name("evaluation.json")
    serializable = {k: v for k, v in res.items() if k != "samples"}
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    if args.save_samples and "samples" in res:
        sample_path = save_json.with_suffix(".samples.pt")
        torch.save(res["samples"], sample_path)
        serializable["samples_path"] = str(sample_path)

    print(json.dumps(serializable, indent=2))


if __name__ == "__main__":
    main()
