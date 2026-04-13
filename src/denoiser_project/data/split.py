from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def make_scene_split(
    manifest_df: pd.DataFrame,
    train_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, list[str]]:
    scenes = sorted(manifest_df["scene"].unique().tolist())
    rng = np.random.default_rng(seed)
    rng.shuffle(scenes)

    n = len(scenes)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    n_train = min(n_train, n)
    n_val = min(n_val, max(0, n - n_train))

    train = scenes[:n_train]
    val = scenes[n_train : n_train + n_val]
    test = scenes[n_train + n_val :]
    return {"train": train, "val": val, "test": test}


def filter_by_split(manifest_df: pd.DataFrame, split: dict[str, list[str]], key: str) -> pd.DataFrame:
    scenes = set(split[key])
    return manifest_df[manifest_df["scene"].isin(scenes)].reset_index(drop=True)


def save_split(split: dict[str, list[str]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(split, f, indent=2)


def load_split(path: str | Path) -> dict[str, list[str]]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data: dict[str, Any] = json.load(f)
    return {
        "train": list(data["train"]),
        "val": list(data["val"]),
        "test": list(data["test"]),
    }
