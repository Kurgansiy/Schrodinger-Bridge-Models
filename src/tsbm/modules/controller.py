"""Full forward drift fine-tuning with a frozen reference."""

from copy import deepcopy

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance, scaled_drift


class Controller(nn.Module):
    def __init__(
        self,
        pretrained: nn.Module,
        variance: Variance,
    ) -> None:
        super().__init__()

        self.reference = deepcopy(pretrained)
        self.reference.requires_grad_(False)
        self.reference.eval()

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
        self.reference.eval()
        return self

    def reference_drift(
        self,
        x: Tensor,
        t: Tensor,
    ) -> Tensor:
        return scaled_drift(
            self.reference(x, t),
            t,
            self.variance,
            "f",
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
            "f",
        )

    def forward(
        self,
        x: Tensor,
        t: Tensor,
    ) -> Tensor:
        prediction = (
            self.model(x, t)
            - self.reference(x, t)
        )

        return scaled_drift(
            prediction,
            t,
            1.0,
            "f",
        )