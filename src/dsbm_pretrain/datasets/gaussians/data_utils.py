"""Analytical one-dimensional Gaussian Schrödinger bridge."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class GaussianBridge:
    mean0: float
    variance0: float
    mean1: float | Tensor
    variance1: float | Tensor
    variance: float

    def __post_init__(self) -> None:
        parameters = (
            self.mean0,
            self.mean1,
            self.variance0,
            self.variance1,
            self.variance,
        )

        # Validation must not detach the values used by the drift equations.
        parameters = tuple(
            value.detach() if isinstance(value, Tensor) else value
            for value in parameters
        )
        if not all(math.isfinite(value) for value in parameters):
            raise ValueError("Bridge parameters must be finite")

        if min(parameters[2:]) <= 0:
            raise ValueError("Variances must be positive")

    @property
    def cross_covariance(self) -> float | Tensor:
        """Cross-covariance of the optimal Gaussian coupling."""
        product = self.variance0 * self.variance1

        radicand = self.variance**2 + 4 * product
        root = radicand.sqrt() if isinstance(radicand, Tensor) else math.sqrt(radicand)
        return 2 * product / (root + self.variance)

    @property
    def coupling_mean(self) -> Tensor:
        """Mean vector of the joint endpoint distribution."""
        return torch.tensor(
            [self.mean0, self.mean1],
            dtype=torch.float64,
        )

    @property
    def coupling_covariance(self) -> Tensor:
        """Covariance matrix of the joint endpoint distribution."""
        c = self.cross_covariance

        return torch.tensor(
            [
                [self.variance0, c],
                [c, self.variance1],
            ],
            dtype=torch.float64,
        )

    def marginal_mean(self, t: Tensor) -> Tensor:
        return (1 - t) * self.mean0 + t * self.mean1

    def marginal_variance(self, t: Tensor) -> Tensor:
        return (
            (1 - t).square() * self.variance0
            + t.square() * self.variance1
            + 2 * t * (1 - t) * self.cross_covariance
            + self.variance * t * (1 - t)
        )

    def drift(
        self,
        x: Tensor,
        t: Tensor,
        direction: str,
    ) -> Tensor:
        """Exact physical drift in the requested integration direction."""
        mean = self.marginal_mean(t)
        variance = self.marginal_variance(t)
        c = self.cross_covariance
        displacement = self.mean1 - self.mean0

        if direction == "f":
            coefficient = (
                (1 - t) * (c - self.variance0)
                + t * (self.variance1 - c - self.variance)
            )
        elif direction == "b":
            coefficient = (
                (1 - t) * (self.variance0 - c - self.variance)
                + t * (c - self.variance1)
            )
            displacement = -displacement
        else:
            raise ValueError(direction)

        return displacement + coefficient / variance * (x - mean)

    def sample_marginal(
        self,
        t: Tensor,
        generator: torch.Generator,
    ) -> Tensor:
        """Sample from the exact marginal at each supplied time."""
        noise = torch.randn(
            t.shape,
            generator=generator,
            dtype=t.dtype,
            device=t.device,
        )

        return (
            self.marginal_mean(t)
            + self.marginal_variance(t).sqrt() * noise
        )

    def sample_coupling(
        self,
        num_samples: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        """Sample paired endpoints from the optimal coupling."""
        if num_samples < 1:
            raise ValueError("Number of samples must be positive")

        noise = torch.randn(
            (num_samples, 2),
            generator=generator,
            device=generator.device,
            dtype=torch.float64,
        )

        c = self.cross_covariance

        x0 = (
            self.mean0
            + math.sqrt(self.variance0) * noise[:, :1]
        )

        conditional_variance = (
            self.variance * c / self.variance0
        )

        x1 = (
            self.mean1
            + c / self.variance0 * (x0 - self.mean0)
            + math.sqrt(conditional_variance) * noise[:, 1:]
        )

        return x0, x1
