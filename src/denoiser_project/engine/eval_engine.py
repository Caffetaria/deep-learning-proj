from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from denoiser_project.data.dataset import rgb_to_log
from denoiser_project.data.manifest import read_manifest
from denoiser_project.data.split import load_split
from denoiser_project.evaluation.baselines import available_baselines, run_baseline
from denoiser_project.io.image_io import read_hdr_image
from denoiser_project.metrics import compute_image_metrics
from denoiser_project.models import build_model
from denoiser_project.models.unet import ModelConfig
from denoiser_project.utils.tiled_inference import run_tiled_inference
from denoiser_project.viz.figures import save_comparison_figure


def _normalize_normal(normal: np.ndarray) -> np.ndarray:
    n = normal.astype(np.float32, copy=False)
    if n.min() >= 0.0 and n.max() <= 1.0:
        n = n * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=2, keepdims=True)
    return n / np.clip(norm, 1e-6, None)


def _to_chw(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def _build_model_input(
    noisy: np.ndarray,
    albedo: np.ndarray | None,
    normal: np.ndarray | None,
    use_aux: bool,
    log_space: bool,
) -> torch.Tensor:
    rgb = rgb_to_log(noisy) if log_space else noisy.astype(np.float32, copy=False)
    if not use_aux:
        x = rgb
    else:
        if albedo is None or normal is None:
            raise ValueError("Auxiliary features requested but missing albedo or normal.")
        x = np.concatenate(
            [
                rgb,
                np.clip(albedo, 0.0, 1.0).astype(np.float32, copy=False),
                _normalize_normal(normal),
            ],
            axis=2,
        )
    return _to_chw(x).unsqueeze(0)


@dataclass
class ModelRunner:
    name: str
    model: torch.nn.Module
    use_aux: bool
    log_space: bool


def _load_runner(spec: dict[str, Any], device: torch.device) -> ModelRunner:
    ckpt = torch.load(spec["checkpoint"], map_location=device)
    source_cfg = ckpt.get("config", {})
    model_cfg = source_cfg.get("model", {})
    data_cfg = source_cfg.get("data", {})

    use_aux = bool(spec.get("use_aux_features", data_cfg.get("use_aux_features", False)))
    log_space = bool(spec.get("log_space", data_cfg.get("log_space", True)))
    model_name = str(spec.get("model_name", model_cfg.get("name", "unet")))
    base_channels = int(spec.get("base_channels", model_cfg.get("base_channels", 48)))
    depth = int(spec.get("depth", model_cfg.get("depth", 4)))
    in_channels = 9 if use_aux else 3

    model = build_model(
        ModelConfig(
            name=model_name,
            in_channels=in_channels,
            base_channels=base_channels,
            depth=depth,
        )
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return ModelRunner(name=spec["name"], model=model, use_aux=use_aux, log_space=log_space)


def evaluate_experiment(config: dict[str, Any]) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(config["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = out_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(config["manifest_path"])
    split = load_split(config["split_path"])
    test_scenes = set(split["test"])
    test_df = manifest[manifest["scene"].isin(test_scenes)].copy()

    spp_filter = config.get("spp_values")
    if spp_filter:
        allowed = set(int(x) for x in spp_filter)
        test_df = test_df[test_df["spp"].isin(allowed)]
    test_df = test_df.reset_index(drop=True)

    runners = [_load_runner(spec, device) for spec in config["models"]]
    baseline_names = available_baselines(include_oidn=bool(config.get("include_oidn", True)))
    clamp_range = tuple(config.get("metric_clamp", [0.0, 1.0]))
    tile_size = int(config.get("tile_size", 256))
    tile_overlap = int(config.get("tile_overlap", 32))
    dataset_root = Path(config["dataset_root"])
    max_figures = int(config.get("num_figures", 20))

    rows: list[dict[str, Any]] = []

    for i, row in tqdm(list(test_df.iterrows()), desc="evaluate"):
        noisy = read_hdr_image(dataset_root / row["noisy"])
        target = read_hdr_image(dataset_root / row["target"])
        albedo = None if pd.isna(row.get("albedo")) else read_hdr_image(dataset_root / row["albedo"])
        normal = None if pd.isna(row.get("normal")) else read_hdr_image(dataset_root / row["normal"])

        target_tensor = _to_chw(target).unsqueeze(0)
        images_for_fig: dict[str, np.ndarray] = {"noisy": noisy}

        sample_meta = {
            "noisy_path": str(dataset_root / row["noisy"]),
            "albedo_path": None if pd.isna(row.get("albedo")) else str(dataset_root / row["albedo"]),
            "normal_path": None if pd.isna(row.get("normal")) else str(dataset_root / row["normal"]),
        }
        for baseline_name in baseline_names:
            pred_np = run_baseline(baseline_name, noisy_rgb=noisy, sample_meta=sample_meta)
            if pred_np is None:
                continue
            pred_tensor = _to_chw(pred_np).unsqueeze(0)
            metrics = compute_image_metrics(pred_tensor, target_tensor, clamp_range=clamp_range)
            rows.append(
                {
                    "method": baseline_name,
                    "scene": row["scene"],
                    "frame": row["frame"],
                    "spp": int(row["spp"]),
                    **metrics,
                }
            )
            images_for_fig[baseline_name] = pred_np

        for runner in runners:
            model_input = _build_model_input(
                noisy=noisy,
                albedo=albedo,
                normal=normal,
                use_aux=runner.use_aux,
                log_space=runner.log_space,
            ).to(device)
            with torch.no_grad():
                pred = run_tiled_inference(runner.model, model_input, tile_size=tile_size, overlap=tile_overlap)
            if runner.log_space:
                pred = torch.expm1(pred)
            pred = pred.clamp_min(0.0).cpu()
            metrics = compute_image_metrics(pred, target_tensor, clamp_range=clamp_range)
            rows.append(
                {
                    "method": runner.name,
                    "scene": row["scene"],
                    "frame": row["frame"],
                    "spp": int(row["spp"]),
                    **metrics,
                }
            )
            images_for_fig[runner.name] = pred.squeeze(0).permute(1, 2, 0).numpy()

        images_for_fig["target"] = target
        if i < max_figures:
            fig_name = f"{row['scene']}_{row['frame']}_spp{int(row['spp'])}.png"
            save_comparison_figure(
                images=images_for_fig,
                output_path=figures_dir / fig_name,
                suptitle=f"{row['scene']} / {row['frame']} / spp {int(row['spp'])}",
            )

    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(out_dir / "metrics_all.csv", index=False)
    summary_df = metrics_df.groupby("method", as_index=False)[["psnr", "ssim", "mse", "mae"]].mean()
    by_spp_df = (
        metrics_df.groupby(["method", "spp"], as_index=False)[["psnr", "ssim", "mse", "mae"]]
        .mean()
        .sort_values(["method", "spp"])
    )
    summary_df.to_csv(out_dir / "metrics_summary.csv", index=False)
    by_spp_df.to_csv(out_dir / "metrics_by_spp.csv", index=False)

    checks: dict[str, bool] = {}
    if "noisy" in summary_df["method"].values:
        noisy_psnr = float(summary_df.loc[summary_df["method"] == "noisy", "psnr"].iloc[0])
        for runner in runners:
            runner_psnr = float(summary_df.loc[summary_df["method"] == runner.name, "psnr"].iloc[0])
            checks[f"{runner.name}_beats_noisy"] = runner_psnr > noisy_psnr
    if len(runners) >= 2:
        ref = float(summary_df.loc[summary_df["method"] == runners[0].name, "psnr"].iloc[0])
        for runner in runners[1:]:
            p = float(summary_df.loc[summary_df["method"] == runner.name, "psnr"].iloc[0])
            checks[f"{runner.name}_beats_{runners[0].name}"] = p > ref

    result = {
        "output_dir": str(out_dir),
        "num_samples": int(len(test_df)),
        "methods": sorted(metrics_df["method"].unique().tolist()),
        "checks": checks,
    }
    with (out_dir / "eval_summary.json").open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result
