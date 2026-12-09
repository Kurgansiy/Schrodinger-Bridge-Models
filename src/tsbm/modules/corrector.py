"""Backward drift fine-tuning with a frozen reference."""

from copy import deepcopy

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance, scaled_drift


class Corrector(nn.Module):
    def __init__(
        self,
        pretrained: nn.Module,
        variance: Variance,
    ) -> None:
        super().__init__()

        self.reference_model = deepcopy(pretrained)
        self.reference_model.requires_grad_(False)
        self.reference_model.eval()

        self.model = deepcopy(pretrained)
        self.model.requires_grad_(True)

        variance = torch.as_tensor(variance)

        if not torch.isfinite(variance).all() or (variance <= 0).any():
            raise ValueError("Variance must be finite and positive")

        self.register_buffer("variance", variance)

    @property
    def sigma(self) -> Tensor:
        return self.variance.sqrt()

    def train(self, mode: bool = True):
        super().train(mode)
        self.reference_model.eval()
        return self

    def reference_drift(
        self,
        x: Tensor,
        t: Tensor,
    ) -> Tensor:
        return scaled_drift(
            self.reference_model(x, t),
            t,
            self.variance,
            "b",
        )

    def drift(
        self,
        x: Tensor,
        t: Tensor,
    ) -> Tensor:
        return scaled_drift(
            self.model(x, t),
            t,
            self.variance,
            "b",
        )

    def reference(self, x: Tensor) -> Tensor:
        t = torch.ones_like(x[:, :1])

        return self.reference_model(x, t) / self.sigma

    def forward(self, x: Tensor) -> Tensor:
        t = torch.ones_like(x[:, :1])

        return self.model(x, t) / self.sigma

    def residual(self, x: Tensor) -> Tensor:
        t = torch.ones_like(x[:, :1])

        return (
            self.model(x, t)
            - self.reference_model(x, t)
        ) / self.sigma