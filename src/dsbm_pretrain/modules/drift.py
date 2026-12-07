"""Time-conditioned drift network compatible with the original DSBM weights."""

import math

import torch
from torch import Tensor, nn


class DriftNet(nn.Module):
    """Predict ``sqrt(remaining) * drift / sigma`` at original time ``t``."""

    def __init__(self, dimension: int, width: int = 128) -> None:
        super().__init__()
        self.register_buffer("frequencies", 2 * math.pi * torch.tensor([1.0, 2.0, 4.0, 8.0]))
        self.layers = nn.Sequential(
            nn.Linear(dimension + 9, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, width),
            nn.SiLU(),
            nn.Linear(width, dimension),
        )
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        phase = t * self.frequencies
        return self.layers(torch.cat([x, t, phase.sin(), phase.cos()], dim=-1))
