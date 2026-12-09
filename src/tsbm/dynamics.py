"""Lean adjoint dynamics and Wiener transition scores."""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import scaled_drift


def transition_score(
    x0: Tensor,
    x1: Tensor,
    variance: Tensor,
) -> Tensor:
    """Terminal transition score of the Wiener reference."""

    return (x0 - x1) / variance


@torch.enable_grad()
def terminal_adjoint(
    reward: Callable[[Tensor], Tensor],
    x1: Tensor,
    corrector_residual: Tensor,
    reward_strength: float,
) -> Tensor:
    """Compute the terminal condition for the lean adjoint."""

    x = x1.detach().requires_grad_(True)

    values = reward(x)

    if values.shape != (x.shape[0],):
        raise ValueError("Reward must have shape (B,)")

    (reward_gradient,) = torch.autograd.grad(
        outputs=values.sum(),
        inputs=x,
    )

    return (
        -reward_strength * reward_gradient
        + corrector_residual.detach()
    ).detach()


@torch.enable_grad()
def lean_adjoint(
    reference_drift: Callable[[Tensor, Tensor], Tensor],
    paths: Tensor,
    times: Tensor,
    terminal: Tensor,
) -> Tensor:
    """Propagate terminal adjoints backward along sampled paths."""

    adjoints = torch.empty_like(paths)

    a = terminal.detach()
    adjoints[:, -1] = a

    for i in reversed(range(times.numel() - 1)):
        dt = times[i + 1] - times[i]

        x = paths[:, i].detach().requires_grad_(True)
        t = times[i].expand(x.shape[0], 1)

        drift = reference_drift(x, t)

        (vjp,) = torch.autograd.grad(
            outputs=drift,
            inputs=x,
            grad_outputs=a,
        )

        a = (a + dt * vjp).detach()

        adjoints[:, i] = a

    if not torch.isfinite(adjoints).all():
        raise FloatingPointError("Nonfinite lean adjoints")

    return adjoints


def trajectory_log_ratio(
    model: nn.Module,
    reference: nn.Module,
    paths: Tensor,
    times: Tensor,
    variance: Tensor,
    direction: str,
) -> Tensor:
    """Log-ratio of learned and reference trajectory densities.

    paths: (..., steps + 1, dimension), in chronological order.
    times: (steps + 1,), increasing from 0 to 1.
    returns: (...,), one log-ratio per trajectory.
    """
    paths = paths.detach()
    times = times.detach()

    dt = times.diff().unsqueeze(-1)

    if direction == "f":
        x = paths[..., :-1, :]
        x_next = paths[..., 1:, :]
        t = times[:-1]

    elif direction == "b":
        x = paths[..., 1:, :]
        x_next = paths[..., :-1, :]
        t = times[1:]

    else:
        raise ValueError(f"Unknown direction: {direction}")

    t = t.expand(x.shape[:-1]).unsqueeze(-1)

    dimension = x.shape[-1]
    flat_x = x.reshape(-1, dimension)
    flat_t = t.reshape(-1, 1)

    drift = scaled_drift(
        model(flat_x, flat_t),
        flat_t,
        variance,
        direction,
    ).reshape_as(x)

    with torch.no_grad():
        reference_drift = scaled_drift(
            reference(flat_x, flat_t),
            flat_t,
            variance,
            direction,
        ).reshape_as(x)

    delta = x_next - x

    residual = delta - drift * dt
    reference_residual = delta - reference_drift * dt

    log_ratio = (
        (reference_residual.square() - residual.square())
        / (2 * variance * dt)
    )

    return log_ratio.sum(dim=(-1, -2))

