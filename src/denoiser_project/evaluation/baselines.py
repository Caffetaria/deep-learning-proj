from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from denoiser_project.io.image_io import read_hdr_image


def _gaussian_kernel(size: int = 5, sigma: float = 1.1) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).unsqueeze(0).unsqueeze(0)
    return kernel


def gaussian_filter(img: np.ndarray, size: int = 5, sigma: float = 1.1) -> np.ndarray:
    x = torch.from_numpy(img.transpose(2, 0, 1)).unsqueeze(0).float()
    k = _gaussian_kernel(size=size, sigma=sigma).repeat(x.shape[1], 1, 1, 1)
    y = F.conv2d(x, k, padding=size // 2, groups=x.shape[1])
    return y.squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)


def bilateral_filter(img: np.ndarray, d: int = 7, sigma_color: float = 0.1, sigma_space: float = 5.0) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        # Fallback to Gaussian if OpenCV bilateral is unavailable.
        return gaussian_filter(img, size=5, sigma=1.1)

    arr = img.astype(np.float32, copy=False)
    out = cv2.bilateralFilter(arr, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)
    return out.astype(np.float32, copy=False)


def _run_oidn_cli(noisy_path: str, output_path: str, albedo_path: str | None, normal_path: str | None) -> bool:
    exe = shutil.which("oidnDenoise")
    if exe is None:
        return False
    cmd = [exe, "-hdr", noisy_path, "-o", output_path]
    if albedo_path:
        cmd.extend(["-alb", albedo_path])
    if normal_path:
        cmd.extend(["-nrm", normal_path])
    try:
        subprocess.run(cmd, check=True, capture_output=True)
    except Exception:
        return False
    return Path(output_path).exists()


def oidn_filter(
    noisy_path: str,
    albedo_path: str | None = None,
    normal_path: str | None = None,
) -> np.ndarray | None:
    with tempfile.TemporaryDirectory(prefix="oidn_") as tmp:
        output = str(Path(tmp) / "oidn_out.exr")
        if not _run_oidn_cli(noisy_path, output, albedo_path, normal_path):
            return None
        return read_hdr_image(output)


def available_baselines(include_oidn: bool) -> list[str]:
    names = ["noisy", "gaussian", "bilateral"]
    if include_oidn and shutil.which("oidnDenoise") is not None:
        names.append("oidn")
    return names


def run_baseline(name: str, noisy_rgb: np.ndarray, sample_meta: dict[str, Any]) -> np.ndarray | None:
    if name == "noisy":
        return noisy_rgb
    if name == "gaussian":
        return gaussian_filter(noisy_rgb)
    if name == "bilateral":
        return bilateral_filter(noisy_rgb)
    if name == "oidn":
        return oidn_filter(
            noisy_path=sample_meta["noisy_path"],
            albedo_path=sample_meta.get("albedo_path"),
            normal_path=sample_meta.get("normal_path"),
        )
    raise ValueError(f"Unknown baseline: {name}")
