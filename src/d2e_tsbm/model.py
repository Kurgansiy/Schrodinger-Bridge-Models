"""Residual controllers from mdavydov, adapted to master's scaled DSBM API."""

from copy import deepcopy

import torch
from torch import nn

from dsbm_pretrain.dynamics import scaled_drift
from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.sampling.sampling import load_weights


def residual_net(inputs, outputs, width=48):
    model = nn.Sequential(
        nn.Linear(inputs, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, outputs),
    )
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    return model


class ScaledControlledDrift(nn.Module):
    """Emit sqrt(remaining)*b/sigma, as required by the shared EM sampler."""

    def __init__(self, pretrained, dimension, width, direction):
        super().__init__()
        self.reference = deepcopy(pretrained).requires_grad_(False).eval()
        self.residual = residual_net(dimension + 1, dimension, width)
        self.direction = direction

    def train(self, mode=True):
        super().train(mode)
        self.reference.eval()
        return self

    def forward(self, x, t):
        remaining = 1 - t if self.direction == "f" else t
        return self.reference(x, t) + remaining.sqrt() * self.residual(torch.cat((x, t), -1))


class ResidualDrift(nn.Module):
    def __init__(self, pretrained, dimension, variance, width, direction):
        super().__init__()
        self.model = ScaledControlledDrift(pretrained, dimension, width, direction)
        self.direction = direction
        variance = torch.as_tensor(variance, dtype=torch.float32)
        if variance.ndim > 1 or variance.numel() not in (1, dimension):
            raise ValueError("Variance must be scalar or one value per coordinate")
        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Variance must be positive and finite")
        self.register_buffer("variance", variance)

    @property
    def sigma(self):
        return self.variance.sqrt()

    def reference_drift(self, x, t):
        return scaled_drift(self.model.reference(x, t), t, self.variance, self.direction)

    def drift(self, x, t):
        return self.reference_drift(x, t) + self.sigma * self(x, t)

    def forward(self, x, t):
        return self.model.residual(torch.cat((x, t), -1))


class D2ETSBM(nn.Module):
    def __init__(self, forward, backward, variance, dimension, residual_width=48, method="clv"):
        super().__init__()
        if method not in ("clv", "ctb"):
            raise ValueError("method must be clv or ctb")
        self.method = method
        self.controller = ResidualDrift(forward, dimension, variance, residual_width, "f")
        self.reversal = ResidualDrift(backward, dimension, variance, residual_width, "b")
        self.partition = residual_net(dimension, 1, residual_width) if method == "ctb" else None

    @property
    def variance(self):
        return self.controller.variance

    @property
    def sigma(self):
        return self.controller.sigma

    def forward(self, x, t):
        return self.controller.drift(x, t)

    def log_partition(self, x0):
        if self.partition is None:
            raise ValueError("cLV has no partition network")
        return self.partition(x0.detach()).squeeze(-1)

    @classmethod
    def from_pretrained(cls, checkpoint, variance, dimension, width=128, **kwargs):
        forward, backward = DriftNet(dimension, width), DriftNet(dimension, width)
        metadata = load_weights(forward, checkpoint, "f")
        load_weights(backward, checkpoint, "b")
        config = metadata.get("config", {})
        stored_variance = config.get("variance", config.get("algorithm", {}).get("variance"))
        if stored_variance is not None and not torch.allclose(
            torch.as_tensor(stored_variance).float(),
            torch.as_tensor(variance).float(),
        ):
            raise ValueError("Configured variance differs from pretrained checkpoint")
        return cls(forward, backward, variance, dimension, **kwargs)
