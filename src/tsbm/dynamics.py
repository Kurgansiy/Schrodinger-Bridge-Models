"""Lean adjoint dynamics and Wiener transition scores."""

from collections.abc import Callable

import torch
from torch import Tensor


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