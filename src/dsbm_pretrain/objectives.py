"""Bridge regression objective with the original positive time weighting."""

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance, bridge_marginal, regression_target


def regression_loss(
    net: nn.Module,
    x0: Tensor,
    x1: Tensor,
    direction: str,
    generator: torch.Generator,
    variance: Variance,
    time_min: float = 0.001,
) -> Tensor:
    """Fit scaled directional drift on exact one-time bridge draws.

    The scaling preserves the population minimizer but changes finite-network
    fitting. Time is drawn before bridge noise to retain seeded reproducibility.
    """
    t = time_min + (1 - 2 * time_min) * torch.rand(
        (len(x0), 1), generator=generator, dtype=x0.dtype, device=x0.device
    )
    noise = torch.randn(x0.shape, generator=generator, dtype=x0.dtype, device=x0.device)
    xt = bridge_marginal(x0, x1, t, noise, variance)
    target = regression_target(xt, x0, x1, t, variance, direction)
    return (net(xt, t) - target).square().mean()


__all__ = ["regression_loss"]
