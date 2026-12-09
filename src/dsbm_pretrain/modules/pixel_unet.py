"""Time-conditioned pixel drift with a flat-state interface to DSBM."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ResidualBlock(nn.Module):
    def __init__(self, inputs, outputs, time_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, inputs)
        self.conv1 = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.time = nn.Linear(time_dim, outputs)
        self.norm2 = nn.GroupNorm(8, outputs)
        self.conv2 = nn.Conv2d(outputs, outputs, 3, padding=1)
        self.skip = nn.Conv2d(inputs, outputs, 1) if inputs != outputs else nn.Identity()

    def forward(self, x, embedding):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.time(F.silu(embedding))[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class PixelUNet(nn.Module):
    """Predict sqrt(remaining)*drift/sigma; time is original t in both directions."""

    def __init__(self, dimension=784, base_channels=32, channel_multipliers=(1, 2, 4)):
        super().__init__()
        if dimension != 784 or tuple(channel_multipliers) != (1, 2, 4):
            raise ValueError("PixelUNet requires 28x28 states and multipliers (1,2,4)")
        if base_channels % 8:
            raise ValueError("base_channels must be divisible by 8")
        c = base_channels
        self.register_buffer(
            "frequencies", torch.exp(-math.log(10000) * torch.arange(c // 2) / (c // 2 - 1))
        )
        self.time = nn.Sequential(nn.Linear(c, 4 * c), nn.SiLU(), nn.Linear(4 * c, 4 * c))
        self.input = nn.Conv2d(1, c, 3, padding=1)
        self.enc0 = ResidualBlock(c, c, 4 * c)
        self.down1 = nn.Conv2d(c, 2 * c, 4, stride=2, padding=1)
        self.enc1 = ResidualBlock(2 * c, 2 * c, 4 * c)
        self.down2 = nn.Conv2d(2 * c, 4 * c, 4, stride=2, padding=1)
        self.middle = ResidualBlock(4 * c, 4 * c, 4 * c)
        self.dec1 = ResidualBlock(6 * c, 2 * c, 4 * c)
        self.dec0 = ResidualBlock(3 * c, c, 4 * c)
        self.output = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, x, t):
        if x.shape[-1] != 784 or t.shape != (*x.shape[:-1], 1):
            raise ValueError("Expected flat states [...,784] and time [...,1]")
        phase = t.reshape(-1, 1) * self.frequencies
        embedding = self.time(torch.cat((phase.sin(), phase.cos()), -1))
        h0 = self.enc0(self.input(x.reshape(-1, 1, 28, 28)), embedding)
        h1 = self.enc1(self.down1(h0), embedding)
        h2 = self.middle(self.down2(h1), embedding)
        h = self.dec1(
            torch.cat((F.interpolate(h2, size=(14, 14), mode="nearest"), h1), 1), embedding
        )
        h = self.dec0(
            torch.cat((F.interpolate(h, size=(28, 28), mode="nearest"), h0), 1), embedding
        )
        return self.output(h).reshape_as(x)
