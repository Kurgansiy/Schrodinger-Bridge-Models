"""Empirical source and target marginal distributions."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


@dataclass(frozen=True)
class Marginals:
    source: Tensor
    target: Tensor

    def __post_init__(self) -> None:
        for name, points in (
            ("source", self.source),
            ("target", self.target),
        ):
            if points.ndim != 2 or min(points.shape) < 1:
                raise ValueError(
                    f"{name} must have nonempty (count, dimension) shape"
                )

            if not points.is_floating_point():
                raise ValueError(f"{name} must be floating-point")

            if not torch.isfinite(points).all():
                raise ValueError(f"{name} must contain finite values")

        if self.source.shape[1] != self.target.shape[1]:
            raise ValueError("Source and target dimensions must match")


def load_marginals(path: str | Path) -> Marginals:
    with np.load(path) as arrays:
        return Marginals(
            source=torch.tensor(arrays["source"], dtype=torch.float32),
            target=torch.tensor(arrays["target"], dtype=torch.float32),
        )