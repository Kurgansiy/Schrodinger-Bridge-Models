"""Empirical coupling construction and sampling."""

from collections.abc import Callable

import torch
from torch import Tensor, nn


class EmpiricalCoupling(nn.Module):
    """Empirical joint distribution of paired endpoints."""

    def __init__(self) -> None:
        super().__init__()

        self.register_buffer("x0", None, persistent=False)
        self.register_buffer("x1", None, persistent=False)

    def update(self, x0: Tensor, x1: Tensor) -> None:
        if x0.ndim != 2 or x0.shape != x1.shape or x0.numel() == 0:
            raise ValueError(
                "Coupling endpoints must have matching nonempty shapes"
            )

        if x0.device != x1.device:
            raise ValueError("Coupling endpoints must be on the same device")

        self.x0 = x0
        self.x1 = x1

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        if self.x0 is None or self.x1 is None:
            raise RuntimeError("Coupling has not been initialized")

        indices = torch.randint(
            len(self.x0),
            (batch_size,),
            generator=generator,
            device=self.x0.device,
        )

        return self.x0[indices], self.x1[indices]


def sample_marginal(
    marginal: Tensor,
    num_samples: int,
    generator: torch.Generator,
) -> Tensor:
    """Sample from an empirical marginal with replacement."""

    indices = torch.randint(
        len(marginal),
        (num_samples,),
        generator=generator,
        device=marginal.device,
    )

    return marginal[indices]


@torch.no_grad()
def sample_coupling(
    model: nn.Module,
    marginal: Tensor,
    sampler: Callable[..., Tensor],
    *,
    direction: str,
    num_samples: int,
    steps: int,
    generator: torch.Generator,
    seed: int,
) -> tuple[Tensor, Tensor]:
    """Construct an empirical coupling using a trained SDE."""

    if direction not in ("f", "b"):
        raise ValueError(f"Unknown direction: {direction}")

    initial_points = sample_marginal(
        marginal,
        num_samples,
        generator,
    )

    generated_endpoints = sampler(
        model,
        initial_points,
        direction=direction,
        steps=steps,
        seed=seed,
    )

    if direction == "f":
        return initial_points, generated_endpoints

    return generated_endpoints, initial_points