from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from denoiser_project.io.image_io import read_hdr_image


@dataclass
class Sample:
    scene: str
    frame: str
    spp: int
    noisy: str
    target: str
    albedo: str | None = None
    normal: str | None = None


def rgb_to_log(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, a_min=0.0, a_max=None)).astype(np.float32, copy=False)


def log_to_rgb(x: np.ndarray) -> np.ndarray:
    return np.expm1(x).astype(np.float32, copy=False)


def _chw(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).float()


def _normalize_normal(normal: np.ndarray) -> np.ndarray:
    n = normal.astype(np.float32, copy=False)
    if n.min() >= 0.0 and n.max() <= 1.0:
        n = n * 2.0 - 1.0
    norm = np.linalg.norm(n, axis=2, keepdims=True)
    return n / np.clip(norm, 1e-6, None)


def _to_samples(df: pd.DataFrame) -> list[Sample]:
    samples: list[Sample] = []
    for row in df.to_dict(orient="records"):
        samples.append(
            Sample(
                scene=str(row["scene"]),
                frame=str(row["frame"]),
                spp=int(row["spp"]),
                noisy=str(row["noisy"]),
                target=str(row["target"]),
                albedo=None if pd.isna(row.get("albedo")) else str(row.get("albedo")),
                normal=None if pd.isna(row.get("normal")) else str(row.get("normal")),
            )
        )
    return samples


class _BCRBaseDataset(Dataset[dict[str, Any]]):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        dataset_root: str | Path,
        use_aux_features: bool,
        log_space: bool,
    ) -> None:
        self.root = Path(dataset_root)
        self.samples = _to_samples(manifest_df)
        self.use_aux_features = use_aux_features
        self.log_space = log_space

    def _load_sample_arrays(self, sample: Sample) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
        noisy = read_hdr_image(self.root / sample.noisy)
        target = read_hdr_image(self.root / sample.target)
        albedo = read_hdr_image(self.root / sample.albedo) if sample.albedo else None
        normal = read_hdr_image(self.root / sample.normal) if sample.normal else None
        return noisy, target, albedo, normal

    def _build_input(self, noisy: np.ndarray, albedo: np.ndarray | None, normal: np.ndarray | None) -> np.ndarray:
        rgb = rgb_to_log(noisy) if self.log_space else noisy.astype(np.float32, copy=False)
        if not self.use_aux_features:
            return rgb

        if albedo is None or normal is None:
            raise ValueError("Auxiliary features requested but albedo/normal is missing.")
        alb = np.clip(albedo, 0.0, 1.0).astype(np.float32, copy=False)
        nrm = _normalize_normal(normal)
        return np.concatenate([rgb, alb, nrm], axis=2)

    def _build_target(self, target: np.ndarray) -> np.ndarray:
        if self.log_space:
            return rgb_to_log(target)
        return target.astype(np.float32, copy=False)


class BCRPatchDataset(_BCRBaseDataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        dataset_root: str | Path,
        patch_size: int = 128,
        samples_per_image: int = 4,
        use_aux_features: bool = False,
        log_space: bool = True,
        augment: bool = True,
    ) -> None:
        super().__init__(
            manifest_df=manifest_df,
            dataset_root=dataset_root,
            use_aux_features=use_aux_features,
            log_space=log_space,
        )
        self.patch_size = patch_size
        self.samples_per_image = samples_per_image
        self.augment = augment

    def __len__(self) -> int:
        return len(self.samples) * self.samples_per_image

    def __getitem__(self, idx: int) -> dict[str, Any]:
        base_idx = idx % len(self.samples)
        sample = self.samples[base_idx]

        noisy, target, albedo, normal = self._load_sample_arrays(sample)
        h, w, _ = noisy.shape
        ps = min(self.patch_size, h, w)

        y0 = np.random.randint(0, h - ps + 1)
        x0 = np.random.randint(0, w - ps + 1)
        sl = np.s_[y0 : y0 + ps, x0 : x0 + ps, :]

        noisy = noisy[sl]
        target = target[sl]
        if albedo is not None:
            albedo = albedo[sl]
        if normal is not None:
            normal = normal[sl]

        x = self._build_input(noisy, albedo, normal)
        y = self._build_target(target)

        if self.augment:
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=1).copy()
                y = np.flip(y, axis=1).copy()
            if np.random.rand() < 0.5:
                x = np.flip(x, axis=0).copy()
                y = np.flip(y, axis=0).copy()

        return {
            "input": _chw(x),
            "target": _chw(y),
            "scene": sample.scene,
            "frame": sample.frame,
            "spp": sample.spp,
        }


class BCRFullImageDataset(_BCRBaseDataset):
    def __init__(
        self,
        manifest_df: pd.DataFrame,
        dataset_root: str | Path,
        use_aux_features: bool,
        log_space: bool,
    ) -> None:
        super().__init__(
            manifest_df=manifest_df,
            dataset_root=dataset_root,
            use_aux_features=use_aux_features,
            log_space=log_space,
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        noisy, target, albedo, normal = self._load_sample_arrays(sample)
        x = self._build_input(noisy, albedo, normal)
        y = self._build_target(target)
        return {
            "input": _chw(x),
            "target": _chw(y),
            "scene": sample.scene,
            "frame": sample.frame,
            "spp": sample.spp,
            "noisy_path": str(self.root / sample.noisy),
            "albedo_path": None if sample.albedo is None else str(self.root / sample.albedo),
            "normal_path": None if sample.normal is None else str(self.root / sample.normal),
        }
