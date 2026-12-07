"""Tilted Schrödinger bridge model."""

from pathlib import Path

from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance
from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.sampling.sampling import load_weights
from tsbm.modules.controller import Controller
from tsbm.modules.corrector import Corrector


class TSBM(nn.Module):
    def __init__(
        self,
        forward: nn.Module,
        backward: nn.Module,
        variance: Variance,
    ) -> None:
        super().__init__()

        self.controller = Controller(forward, variance)
        self.corrector = Corrector(backward, variance)

    @property
    def variance(self) -> Tensor:
        return self.controller.variance

    @property
    def sigma(self) -> Tensor:
        return self.controller.sigma

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        return self.controller.drift(x, t)

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str | Path,
        variance: Variance,
        **model_kwargs,
    ) -> "TSBM":
        forward = DriftNet(**model_kwargs)
        backward = DriftNet(**model_kwargs)

        load_weights(forward, checkpoint, "f")
        load_weights(backward, checkpoint, "b")

        return cls(
            forward=forward,
            backward=backward,
            variance=variance,
        )