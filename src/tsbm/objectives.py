"""TSBM controller and corrector matching objectives."""

from torch import Tensor

from tsbm.dynamics import transition_score


def controller_loss(
    control: Tensor,
    adjoint: Tensor,
    sigma: Tensor,
) -> Tensor:
    residual = control + sigma * adjoint.detach()

    return residual.square().sum(dim=-1).mean()


def corrector_loss(
    prediction: Tensor,
    x0: Tensor,
    x1: Tensor,
    variance: Tensor,
) -> Tensor:
    target = transition_score(
        x0,
        x1,
        variance,
    )

    return (
        prediction - target.detach()
    ).square().sum(dim=-1).mean()