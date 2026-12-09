"""Conditional IPF objectives ported from mdavydov/posttraining/core.py.

Paths are [batch, time, dimension], with original time increasing from 0 to 1.
Every state and all forward-step targets are stop-gradient. Fixed, diagonal
variance is shared by forward/backward kernels, including the final step.
"""

import math

import torch
from torch import Tensor


def transitions(path: Tensor, times: Tensor, backward: bool = False):
    path, times = path.detach(), times.detach().to(path)
    if path.ndim != 3 or times.ndim != 1 or path.shape[1] != times.numel():
        raise ValueError("Expected paths [batch, time, dimension] and matching time grid")
    if times.numel() < 2 or times[0] != 0 or times[-1] != 1 or not (times.diff() > 0).all():
        raise ValueError("Times must increase strictly from 0 to 1")
    left, right = path[:, :-1], path[:, 1:]
    t = (times[1:] if backward else times[:-1])[None, :, None].expand_as(left[..., :1])
    dt = times.diff()[None, :, None]
    return (right, t, left, dt) if backward else (left, t, right, dt)


def _sigma(variance, path):
    variance = torch.as_tensor(variance, device=path.device, dtype=path.dtype).detach()
    if variance.ndim > 1 or variance.numel() not in (1, path.shape[-1]):
        raise ValueError("Variance must be scalar or one value per coordinate")
    if not torch.isfinite(variance).all() or (variance <= 0).any():
        raise ValueError("Variance must be positive and finite")
    return variance.sqrt()


def path_log_ratio(path, times, reference_drift, residual, variance, *, backward=False):
    """log(p_theta/p_ref) forward; log(p_ref/p_phi) backward (spec §2.1).

    Backward drift points toward decreasing original time; it is evaluated at
    the RIGHT endpoint, with positive dt. No sign flip or t -> 1-t substitution.
    This function differentiates residual only; discrepancy freezes reversal.
    """
    x, t, y, dt = transitions(path, times, backward)
    sigma = _sigma(variance, path)
    with torch.no_grad():
        innovation = (y - x - reference_drift(x, t) * dt) / sigma
    control = residual(x, t)
    ratio = (control * innovation - 0.5 * control.square() * dt).sum((1, 2))
    return -ratio if backward else ratio


def discrepancy(model, path, times, reward, beta):
    if not math.isfinite(beta) or beta <= 0:
        raise ValueError("beta must be positive and finite")
    path = path.detach()
    with torch.no_grad():
        values = reward(path[:, -1])
        if values.shape != (len(path),):
            raise ValueError("Reward must return one scalar per path")
        backward = path_log_ratio(
            path,
            times,
            model.reversal.reference_drift,
            model.reversal,
            model.variance,
            backward=True,
        )
    forward = path_log_ratio(
        path,
        times,
        model.controller.reference_drift,
        model.controller,
        model.variance,
    )
    return forward + backward - values / beta


def clv_loss(grouped_delta):
    """Unbiased conditional variance, exactly 1/[B(K-1)] (spec §2.2a)."""
    if grouped_delta.ndim != 2 or grouped_delta.shape[1] < 2:
        raise ValueError("Expected [sources, independent paths per source >= 2]")
    return grouped_delta.var(dim=1, unbiased=True).mean()


def ctb_loss(delta, log_partition):
    """Source-conditional trajectory balance; log_partition is log Z(x0)."""
    if delta.ndim != 1 or delta.shape != log_partition.shape:
        raise ValueError("Partition and discrepancy must have matching [batch] shapes")
    return (delta + log_partition).square().mean()


def backward_mle(model, path, times):
    """Full fixed-variance Gaussian NLL, summed over time and coordinates (§3)."""
    x, t, y, dt = transitions(path, times, backward=True)
    sigma = _sigma(model.variance, path)
    with torch.no_grad():
        innovation = (y - x - model.reversal.reference_drift(x, t) * dt) / sigma
    error = innovation - model.reversal(x, t) * dt
    return (
        (0.5 * (error.square() / dt + (2 * math.pi * sigma.square() * dt).log())).sum((1, 2)).mean()
    )
