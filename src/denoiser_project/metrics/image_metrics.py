from __future__ import annotations

from typing import Iterable

import torch
import torch.nn.functional as F


def _gaussian_kernel(window_size: int = 11, sigma: float = 1.5, device: torch.device | None = None) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel


def _ssim(pred: torch.Tensor, target: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    kernel = _gaussian_kernel(device=pred.device)
    channels = pred.shape[1]
    kernel = kernel.repeat(channels, 1, 1, 1)

    mu_x = F.conv2d(pred, kernel, padding=5, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=5, groups=channels)
    sigma_x = F.conv2d(pred * pred, kernel, padding=5, groups=channels) - mu_x * mu_x
    sigma_y = F.conv2d(target * target, kernel, padding=5, groups=channels) - mu_y * mu_y
    sigma_xy = F.conv2d(pred * target, kernel, padding=5, groups=channels) - mu_x * mu_y

    num = (2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (sigma_x + sigma_y + c2)
    ssim_map = num / den.clamp_min(1e-8)
    return ssim_map.mean()


def compute_image_metrics(
    pred: torch.Tensor,
    target: torch.Tensor,
    clamp_range: tuple[float, float] = (0.0, 1.0),
) -> dict[str, float]:
    if pred.ndim != 4 or target.ndim != 4:
        raise ValueError("Expected BCHW tensors for metrics.")
    pred = pred.float()
    target = target.float()

    if clamp_range is not None:
        lo, hi = clamp_range
        pred = pred.clamp(lo, hi)
        target = target.clamp(lo, hi)

    mse = torch.mean((pred - target) ** 2).item()
    mae = torch.mean(torch.abs(pred - target)).item()
    peak = clamp_range[1] if clamp_range is not None else 1.0
    psnr = float(-10.0 * torch.log10(torch.tensor(mse + 1e-12) / (peak**2)))
    ssim = float(_ssim(pred, target, data_range=peak))
    return {"mse": float(mse), "mae": float(mae), "psnr": psnr, "ssim": ssim}


def reduce_metric_dicts(metrics: Iterable[dict[str, float]]) -> dict[str, float]:
    metrics = list(metrics)
    if not metrics:
        return {}
    keys = metrics[0].keys()
    return {k: float(sum(m[k] for m in metrics) / len(metrics)) for k in keys}
