from __future__ import annotations

import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    def __init__(self, epsilon: float = 1e-3) -> None:
        super().__init__()
        self.eps = epsilon

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.mean(torch.sqrt((pred - target) ** 2 + self.eps**2))


def build_loss(name: str) -> nn.Module:
    key = name.lower()
    if key == "l1":
        return nn.L1Loss()
    if key == "mse":
        return nn.MSELoss()
    if key == "charbonnier":
        return CharbonnierLoss()
    raise ValueError(f"Unsupported loss: {name}")
