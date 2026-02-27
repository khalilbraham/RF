#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirror_rfm_graph.data import SyntheticGraphDatasetConfig, build_synthetic_dataset
from mirror_rfm_graph.eval.pipeline import EvaluationConfig, evaluate_generator
from mirror_rfm_graph.geometry import DegreeBarrierMirrorMap, MirrorMapConfig, ReducedLaplacianChart
from mirror_rfm_graph.models import DualTimeConditionedMLP, VectorFieldConfig
from mirror_rfm_graph.projection import ProjectionConfig
from mirror_rfm_graph.training import TrainingConfig, train_model
from mirror_rfm_graph.utils import seed_all


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train mirror flow matching on a synthetic bounded-degree graph dataset.")
    p.add_argument("--output-dir", type=str, default="runs/mirror_rfm_demo")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-graphs", type=int, default=2000)
    p.add_argument("--n-nodes", type=int, default=8)
    p.add_argument("--max-valency", type=int, default=4)
    p.add_argument("--reserve-capacity", type=int, default=1)
    p.add_argument("--extra-edge-prob", type=float, default=0.25)
    p.add_argument("--mu-logdet", type=float, default=1.0)
    p.add_argument("--degree-margin", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--depth", type=int, default=4)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--eval-after-train", action="store_true", default=True)
    p.add_argument("--no-eval-after-train", dest="eval_after_train", action="store_false")
    p.add_argument("--eval-samples", type=int, default=256)
    p.add_argument("--eval-ode-steps", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_all(args.seed)

    chart = ReducedLaplacianChart(n_nodes=args.n_nodes, dtype=torch.float64, device=torch.device("cpu"))
    mirror_cfg = MirrorMapConfig(mu_logdet=args.mu_logdet, degree_margin=args.degree_margin)
    mirror = DegreeBarrierMirrorMap(chart, mirror_cfg)

    data_cfg = SyntheticGraphDatasetConfig(
        n_graphs=args.n_graphs,
        n_nodes=args.n_nodes,
        max_valency=args.max_valency,
        reserve_capacity=args.reserve_capacity,
        extra_edge_prob=args.extra_edge_prob,
        seed=args.seed,
    )
    bundle = build_synthetic_dataset(data_cfg, chart, mirror)

    vf_cfg = VectorFieldConfig(
        z_dim=chart.svec_dim,
        n_nodes=args.n_nodes,
        hidden_dim=args.hidden_dim,
        depth=args.depth,
    )
    model = DualTimeConditionedMLP(vf_cfg)

    train_cfg = TrainingConfig(
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        device=args.device,
        seed=args.seed,
    )

    checkpoint_payload = {
        "chart_config": {"n_nodes": args.n_nodes, "dtype": str(chart.dtype).split(".")[-1]},
        "mirror_config": asdict(mirror_cfg),
        "model_config": asdict(vf_cfg),
        "data_config": asdict(data_cfg),
        "datasets": {
            "train": {k: v.clone() for k, v in bundle.train.tensors.items()},
            "val": {k: v.clone() for k, v in bundle.val.tensors.items()},
            "test": {k: v.clone() for k, v in bundle.test.tensors.items()},
        },
    }

    train_out = train_model(
        model,
        bundle.train,
        bundle.val,
        train_cfg,
        output_dir=out_dir,
        checkpoint_payload=checkpoint_payload,
    )

    summary = {
        "best_val_loss": float(train_out["best_val_loss"]),
        "checkpoint_path": train_out.get("checkpoint_path"),
        "n_train": len(bundle.train),
        "n_val": len(bundle.val),
        "n_test": len(bundle.test),
    }

    if args.eval_after_train:
        eval_cfg = EvaluationConfig(
            num_samples=args.eval_samples,
            ode_steps=args.eval_ode_steps,
            projection=ProjectionConfig(),
            device=args.device,
        )
        eval_res = evaluate_generator(
            train_out["model"],
            chart=chart,
            mirror=mirror,
            valency=bundle.raw["valency"][0],
            reference_graphs=bundle.test.tensors["A"],
            config=eval_cfg,
            return_samples=False,
        )
        with open(out_dir / "eval.json", "w", encoding="utf-8") as f:
            json.dump(eval_res, f, indent=2)
        summary["eval"] = eval_res

    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
