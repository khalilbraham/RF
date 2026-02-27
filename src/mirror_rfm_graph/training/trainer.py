from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from ..data.synthetic import TensorGraphDataset
from ..models.vector_field import DualTimeConditionedMLP
from .flow_matching import flow_matching_loss


@dataclass
class TrainingConfig:
    batch_size: int = 128
    epochs: int = 100
    lr: float = 3e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    eval_every: int = 1
    num_workers: int = 0
    device: str = "cpu"
    amp: bool = False
    seed: int = 0


def _epoch_pass(
    model: DualTimeConditionedMLP,
    loader: DataLoader,
    *,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: torch.device,
    generator: torch.Generator | None = None,
    grad_clip_norm: float = 1.0,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    losses: List[float] = []
    target_norms: List[float] = []
    pred_norms: List[float] = []

    for batch in loader:
        z1 = batch["z"].to(device=device, dtype=next(model.parameters()).dtype)
        valency = batch["valency"].to(device=device, dtype=next(model.parameters()).dtype)
        loss, stats = flow_matching_loss(model, z1, valency, generator=generator)

        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if grad_clip_norm is not None and grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        losses.append(stats["loss"])
        target_norms.append(stats["target_norm"])
        pred_norms.append(stats["pred_norm"])

    return {
        "loss": float(sum(losses) / max(len(losses), 1)),
        "target_norm": float(sum(target_norms) / max(len(target_norms), 1)),
        "pred_norm": float(sum(pred_norms) / max(len(pred_norms), 1)),
    }


def train_model(
    model: DualTimeConditionedMLP,
    train_dataset: TensorGraphDataset,
    val_dataset: TensorGraphDataset,
    config: TrainingConfig,
    *,
    output_dir: str | Path | None = None,
    checkpoint_payload: Optional[dict] = None,
) -> Dict[str, object]:
    device = torch.device(config.device)
    model = model.to(device)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        drop_last=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    train_gen = torch.Generator(device="cpu")
    train_gen.manual_seed(config.seed)
    eval_gen = torch.Generator(device="cpu")
    eval_gen.manual_seed(config.seed + 1)

    history: List[Dict[str, float]] = []
    best_val = float("inf")
    best_state = None

    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config.epochs + 1):
        train_stats = _epoch_pass(
            model,
            train_loader,
            optimizer=optimizer,
            device=device,
            generator=train_gen,
            grad_clip_norm=config.grad_clip_norm,
        )
        row = {"epoch": float(epoch), "train_loss": train_stats["loss"]}

        if epoch % config.eval_every == 0 or epoch == config.epochs:
            with torch.no_grad():
                val_stats = _epoch_pass(
                    model,
                    val_loader,
                    optimizer=None,
                    device=device,
                    generator=eval_gen,
                    grad_clip_norm=config.grad_clip_norm,
                )
            row.update({"val_loss": val_stats["loss"]})
            if val_stats["loss"] < best_val:
                best_val = val_stats["loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(row)

        if out_dir is not None and epoch % max(config.eval_every, 1) == 0:
            hist_path = out_dir / "history.pt"
            torch.save(history, hist_path)

    if best_state is not None:
        model.load_state_dict(best_state)

    result = {
        "model": model,
        "history": history,
        "best_val_loss": best_val,
    }

    if out_dir is not None:
        payload = dict(checkpoint_payload or {})
        payload.update(
            {
                "model_state": model.state_dict(),
                "train_config": asdict(config),
                "history": history,
                "best_val_loss": best_val,
            }
        )
        ckpt_path = out_dir / "checkpoint.pt"
        torch.save(payload, ckpt_path)
        result["checkpoint_path"] = str(ckpt_path)

    return result
