from __future__ import annotations

from pathlib import Path
from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np


def _tonemap(img: np.ndarray, gamma: float = 2.2) -> np.ndarray:
    x = np.clip(img, 0.0, None)
    x = x / (1.0 + x)
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / gamma)


def save_comparison_figure(
    images: Mapping[str, np.ndarray],
    output_path: str | Path,
    suptitle: str | None = None,
) -> None:
    names = list(images.keys())
    n = len(names)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4), dpi=120)
    if n == 1:
        axes = [axes]
    for ax, name in zip(axes, names):
        arr = _tonemap(images[name])
        ax.imshow(arr)
        ax.set_title(name)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle)
    fig.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
