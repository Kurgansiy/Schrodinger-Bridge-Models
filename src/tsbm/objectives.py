"""TSBM training objectives."""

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
    target = transition_score(x0, x1, variance)

    return (
        prediction - target.detach()
    ).square().sum(dim=-1).mean()


def conditional_log_variance_loss(
    forward_log_ratio: Tensor,
    backward_log_ratio: Tensor,
    reward: Tensor,
    reward_strength: float,
) -> Tensor:
    """Conditional log variance over trajectories sharing x0."""
    residual = (
        forward_log_ratio
        - backward_log_ratio.detach()
        - reward_strength * reward.detach()
    )

    return residual.var(dim=-1, unbiased=True).mean()


def backward_mle_loss(
    backward_log_ratio: Tensor,
) -> Tensor:
    """Backward maximum likelihood up to a frozen reference term."""
    return -backward_log_ratio.mean()