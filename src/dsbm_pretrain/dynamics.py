"""Brownian bridges and scaled directional drift parameterization.

The horizon is one and variance always means sigma squared. Backward drift
uses original time t even though its diffusion integrates in s = 1 - t.
"""

from collections.abc import Sequence

import torch
from torch import Tensor

Variance = Tensor | Sequence[float] | float


def bridge_marginal(x0: Tensor, x1: Tensor, t: Tensor, noise: Tensor, variance: Variance) -> Tensor:
    """Exact one-time Brownian bridge draw, with noise of shape ``x0.shape``."""
    variance = torch.as_tensor(variance, dtype=x0.dtype, device=x0.device)
    mean = (1 - t) * x0 + t * x1
    bridge_variance = variance * t * (1 - t)
    return mean + bridge_variance.sqrt() * noise


def bridge_paths(
    x0: Tensor,
    x1: Tensor,
    times: Tensor | Sequence[float],
    variance: Variance,
    seed: int = 0,
) -> Tensor:
    """Draw the joint bridge law on a strictly increasing grid from zero to one.

    Returns ``(batch, time, dimension)``. Shared Wiener increments preserve
    conditional covariance ``variance * (min(s, t) - s*t)``.
    """
    x0 = torch.as_tensor(x0)
    x1 = torch.as_tensor(x1)
    times = torch.as_tensor(times, dtype=x0.dtype, device=x0.device)
    v = torch.as_tensor(variance, dtype=x0.dtype, device=x0.device)
    if x0.shape != x1.shape or x0.ndim != 2:
        raise ValueError("Endpoints must have equal (batch, dimension) shapes")
    if (
        times.ndim != 1
        or len(times) < 2
        or times[0] != 0
        or times[-1] != 1
        or not (times.diff() > 0).all()
    ):
        raise ValueError("Times must increase strictly from 0 to 1")
    if not torch.isfinite(v).all() or (v <= 0).any():
        raise ValueError("Variance must be positive and finite")
    generator = torch.Generator(device=x0.device).manual_seed(seed)
    increments = torch.randn(
        (len(x0), len(times) - 1, x0.shape[1]),
        generator=generator,
        dtype=x0.dtype,
        device=x0.device,
    )
    increments = increments * times.diff()[None, :, None].sqrt()
    wiener = torch.cat([torch.zeros_like(x0[:, None]), increments.cumsum(dim=1)], dim=1)
    t = times[None, :, None]
    mean = (1 - t) * x0[:, None] + t * x1[:, None]
    centered_wiener = wiener - t * wiener[:, -1:]
    return mean + v.sqrt() * centered_wiener


def regression_target(
    xt: Tensor,
    x0: Tensor,
    x1: Tensor,
    t: Tensor,
    variance: Variance,
    direction: str,
) -> Tensor:
    """Return the scaled bridge drift used in time-weighted regression."""
    if direction not in ("f", "b"):
        raise ValueError(direction)
    remaining = 1 - t if direction == "f" else t
    endpoint = x1 if direction == "f" else x0
    sigma = torch.as_tensor(variance, dtype=x0.dtype, device=x0.device).sqrt()
    return (endpoint - xt) / (sigma * remaining.sqrt())


def scaled_drift(prediction: Tensor, t: Tensor, variance: Variance, direction: str) -> Tensor:
    """Restore physical drift from the network's dimensionless prediction."""
    if direction not in ("f", "b"):
        raise ValueError(direction)
    remaining = 1 - t if direction == "f" else t
    sigma = torch.as_tensor(variance, dtype=prediction.dtype, device=prediction.device).sqrt()
    return sigma * prediction / remaining.sqrt()


__all__ = ["bridge_marginal", "bridge_paths", "regression_target", "scaled_drift"]
