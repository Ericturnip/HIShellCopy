"""A compact 3D U-Net baseline for standardized HI cube patches."""

from __future__ import annotations

import torch
from torch import nn


def _group_count(channels: int) -> int:
    for groups in (8, 4, 2):
        if channels % groups == 0:
            return groups
    return 1


class ConvBlock3D(nn.Module):
    """Two 3D convolutions with batch-size-independent normalization."""

    def __init__(self, in_channels: int, out_channels: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_group_count(out_channels), out_channels),
            nn.SiLU(inplace=True),
        ]
        if dropout:
            layers.append(nn.Dropout3d(dropout))
        layers.extend(
            [
                nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(_group_count(out_channels), out_channels),
                nn.SiLU(inplace=True),
            ]
        )
        self.net = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


class CompactUNet3D(nn.Module):
    """Shape-preserving `(B,C,V,Y,X)` segmentation network returning logits."""

    def __init__(
        self,
        *,
        in_channels: int = 2,
        out_channels: int = 1,
        base_filters: int = 12,
        depth: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if in_channels < 1 or out_channels < 1 or base_filters < 1 or depth < 1:
            raise ValueError("channels, base_filters, and depth must be positive")
        self.in_channels = int(in_channels)
        self.depth = int(depth)
        self.down_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()
        channels = self.in_channels
        filters = int(base_filters)
        for level in range(self.depth):
            self.down_blocks.append(
                ConvBlock3D(channels, filters, dropout=float(dropout) if level > 0 else 0.0)
            )
            self.pools.append(nn.MaxPool3d(kernel_size=2))
            channels = filters
            filters *= 2
        self.bottleneck = ConvBlock3D(channels, filters, dropout=float(dropout))

        self.up_convs = nn.ModuleList()
        self.up_blocks = nn.ModuleList()
        for level in reversed(range(self.depth)):
            filters //= 2
            self.up_convs.append(nn.ConvTranspose3d(filters * 2, filters, kernel_size=2, stride=2))
            self.up_blocks.append(
                ConvBlock3D(filters * 2, filters, dropout=float(dropout) if level > 0 else 0.0)
            )
        self.output_logits = nn.Conv3d(filters, int(out_channels), kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 5:
            raise ValueError("CompactUNet3D expects a five-dimensional (B,C,V,Y,X) tensor")
        if inputs.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, received {inputs.shape[1]}")
        divisor = 2**self.depth
        if any(size % divisor for size in inputs.shape[-3:]):
            raise ValueError(f"V, Y, and X dimensions must be divisible by {divisor}")

        skips: list[torch.Tensor] = []
        output = inputs
        for block, pool in zip(self.down_blocks, self.pools):
            output = block(output)
            skips.append(output)
            output = pool(output)
        output = self.bottleneck(output)
        for up, block, skip in zip(self.up_convs, self.up_blocks, reversed(skips)):
            output = up(output)
            output = torch.cat((output, skip), dim=1)
            output = block(output)
        return self.output_logits(output)


__all__ = ["CompactUNet3D", "ConvBlock3D"]
