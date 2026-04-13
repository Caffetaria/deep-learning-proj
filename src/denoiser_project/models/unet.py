from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 3,
        base_channels: int = 48,
        depth: int = 4,
    ) -> None:
        super().__init__()
        if depth < 2:
            raise ValueError("UNet depth must be at least 2.")

        self.down_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        ch = in_channels
        widths = [base_channels * (2**i) for i in range(depth)]

        for width in widths:
            self.down_blocks.append(ConvBlock(ch, width))
            self.pools.append(nn.MaxPool2d(kernel_size=2))
            ch = width

        self.bottleneck = ConvBlock(widths[-1], widths[-1] * 2)
        ch = widths[-1] * 2

        for width in reversed(widths):
            self.up_convs.append(nn.ConvTranspose2d(ch, width, kernel_size=2, stride=2))
            self.up_blocks.append(ConvBlock(width * 2, width))
            ch = width

        self.head = nn.Conv2d(widths[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips: list[torch.Tensor] = []
        out = x
        for down, pool in zip(self.down_blocks, self.pools):
            out = down(out)
            skips.append(out)
            out = pool(out)

        out = self.bottleneck(out)

        for up_conv, up_block, skip in zip(self.up_convs, self.up_blocks, reversed(skips)):
            out = up_conv(out)
            if out.shape[-2:] != skip.shape[-2:]:
                out = torch.nn.functional.interpolate(
                    out, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            out = torch.cat([out, skip], dim=1)
            out = up_block(out)

        return self.head(out)


class ResidualUNet(nn.Module):
    """
    Residual denoiser that predicts RGB correction and adds it to noisy RGB input.
    """

    def __init__(self, in_channels: int, base_channels: int = 48, depth: int = 4) -> None:
        super().__init__()
        self.body = UNet(
            in_channels=in_channels,
            out_channels=3,
            base_channels=base_channels,
            depth=depth,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.body(x)
        return x[:, :3] + delta


@dataclass
class ModelConfig:
    name: str
    in_channels: int
    base_channels: int = 48
    depth: int = 4


def build_model(config: ModelConfig) -> nn.Module:
    if config.name == "unet":
        return UNet(
            in_channels=config.in_channels,
            out_channels=3,
            base_channels=config.base_channels,
            depth=config.depth,
        )
    if config.name == "residual_unet":
        return ResidualUNet(
            in_channels=config.in_channels,
            base_channels=config.base_channels,
            depth=config.depth,
        )
    raise ValueError(f"Unsupported model name: {config.name}")
