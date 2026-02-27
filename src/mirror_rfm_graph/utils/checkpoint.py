from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch

from ..geometry.laplacian import ReducedLaplacianChart
from ..geometry.mirror_map import DegreeBarrierMirrorMap, MirrorMapConfig
from ..models.vector_field import DualTimeConditionedMLP, VectorFieldConfig


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(Path(path), map_location=map_location)


def build_chart_mirror_model_from_checkpoint(
    checkpoint: dict,
    *,
    device: str = "cpu",
) -> Tuple[ReducedLaplacianChart, DegreeBarrierMirrorMap, DualTimeConditionedMLP]:
    chart_cfg = checkpoint["chart_config"]
    mirror_cfg = checkpoint["mirror_config"]
    model_cfg = checkpoint["model_config"]

    dtype_name = chart_cfg.get("dtype", "float64")
    dtype = getattr(torch, dtype_name)
    chart = ReducedLaplacianChart(n_nodes=int(chart_cfg["n_nodes"]), dtype=dtype, device=torch.device(device))
    mirror = DegreeBarrierMirrorMap(chart, MirrorMapConfig(**mirror_cfg))
    model = DualTimeConditionedMLP(VectorFieldConfig(**model_cfg))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return chart, mirror, model
