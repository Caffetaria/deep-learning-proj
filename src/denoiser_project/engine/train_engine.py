from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from denoiser_project.data.dataset import BCRFullImageDataset, BCRPatchDataset
from denoiser_project.data.manifest import read_manifest
from denoiser_project.data.split import filter_by_split, load_split, make_scene_split, save_split
from denoiser_project.losses import build_loss
from denoiser_project.metrics import compute_image_metrics, reduce_metric_dicts
from denoiser_project.models import build_model
from denoiser_project.models.unet import ModelConfig
from denoiser_project.utils.seed import set_seed
from denoiser_project.utils.tiled_inference import run_tiled_inference


def _to_linear(x: torch.Tensor, log_space: bool) -> torch.Tensor:
    return torch.expm1(x) if log_space else x


def _build_scheduler(optimizer: torch.optim.Optimizer, total_steps: int, warmup_steps: int) -> LambdaLR:
    warmup_steps = max(1, warmup_steps)
    total_steps = max(total_steps, warmup_steps + 1)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, t)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def _validate(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    log_space: bool,
    metric_clamp: tuple[float, float],
    tile_size: int,
    tile_overlap: int,
) -> dict[str, float]:
    model.eval()
    all_metrics: list[dict[str, float]] = []
    for batch in tqdm(loader, desc="val", leave=False):
        x = batch["input"].to(device)
        y = batch["target"].to(device)
        pred = run_tiled_inference(model, x, tile_size=tile_size, overlap=tile_overlap)

        pred_lin = _to_linear(pred, log_space=log_space)
        y_lin = _to_linear(y, log_space=log_space)
        all_metrics.append(compute_image_metrics(pred_lin, y_lin, clamp_range=metric_clamp))
    return reduce_metric_dicts(all_metrics)


def train_experiment(config: dict[str, Any]) -> dict[str, Any]:
    set_seed(int(config.get("seed", 42)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(config["experiment"]["output_dir"]) / config["experiment"]["name"]
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(config["data"]["manifest_path"])
    split_path = Path(config["data"]["split_path"])
    if split_path.exists():
        split = load_split(split_path)
    else:
        split = make_scene_split(
            manifest_df=manifest,
            train_ratio=float(config["data"]["split"]["train_ratio"]),
            val_ratio=float(config["data"]["split"]["val_ratio"]),
            seed=int(config["data"]["split"]["seed"]),
        )
        save_split(split, split_path)

    train_df = filter_by_split(manifest, split, "train")
    val_df = filter_by_split(manifest, split, "val")

    use_aux = bool(config["data"]["use_aux_features"])
    log_space = bool(config["data"]["log_space"])

    train_ds = BCRPatchDataset(
        manifest_df=train_df,
        dataset_root=config["data"]["dataset_root"],
        patch_size=int(config["data"]["patch_size"]),
        samples_per_image=int(config["data"]["samples_per_image"]),
        use_aux_features=use_aux,
        log_space=log_space,
        augment=bool(config["data"].get("augment", True)),
    )
    val_ds = BCRFullImageDataset(
        manifest_df=val_df,
        dataset_root=config["data"]["dataset_root"],
        use_aux_features=use_aux,
        log_space=log_space,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["train"]["batch_size"]),
        shuffle=True,
        num_workers=int(config["data"].get("num_workers", 4)),
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, int(config["data"].get("num_workers", 4) // 2)),
        pin_memory=True,
    )

    in_channels = 9 if use_aux else 3
    model = build_model(
        ModelConfig(
            name=config["model"]["name"],
            in_channels=in_channels,
            base_channels=int(config["model"]["base_channels"]),
            depth=int(config["model"]["depth"]),
        )
    ).to(device)
    criterion = build_loss(config["train"].get("loss", "l1"))
    optimizer = AdamW(
        model.parameters(),
        lr=float(config["train"]["lr"]),
        weight_decay=float(config["train"]["weight_decay"]),
    )

    epochs = int(config["train"]["epochs"])
    total_steps = epochs * max(1, len(train_loader))
    warmup_steps = int(config["train"].get("warmup_epochs", 5)) * max(1, len(train_loader))
    scheduler = _build_scheduler(optimizer, total_steps=total_steps, warmup_steps=warmup_steps)

    scaler = torch.amp.GradScaler(enabled=bool(config["train"].get("amp", True)))
    metric_clamp = tuple(config["eval"].get("metric_clamp", [0.0, 1.0]))
    tile_size = int(config["eval"].get("tile_size", 256))
    tile_overlap = int(config["eval"].get("tile_overlap", 32))

    history: list[dict[str, float]] = []
    best_psnr = -float("inf")
    best_path = ckpt_dir / "best.pt"
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        progress = tqdm(train_loader, desc=f"train {epoch}/{epochs}", leave=False)
        for batch in progress:
            x = batch["input"].to(device, non_blocking=True)
            y = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.autocast(device_type=device.type, enabled=bool(config["train"].get("amp", True))):
                pred = model(x)
                loss = criterion(pred, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            train_loss_sum += float(loss.item())
            global_step += 1
            progress.set_postfix(loss=f"{loss.item():.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = train_loss_sum / max(1, len(train_loader))
        val_metrics = _validate(
            model=model,
            loader=val_loader,
            device=device,
            log_space=log_space,
            metric_clamp=metric_clamp,
            tile_size=tile_size,
            tile_overlap=tile_overlap,
        )
        row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
        history.append(row)

        if val_metrics.get("psnr", -float("inf")) > best_psnr:
            best_psnr = val_metrics["psnr"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "config": config,
                    "best_psnr": best_psnr,
                },
                best_path,
            )

        torch.save(
            {"epoch": epoch, "model_state": model.state_dict(), "config": config},
            ckpt_dir / "last.pt",
        )

        pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)

    summary = {"best_psnr": best_psnr, "best_checkpoint": str(best_path), "output_dir": str(out_dir)}
    with (out_dir / "train_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
