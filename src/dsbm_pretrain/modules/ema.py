"""Exponential moving averages for inference models."""

import copy

import torch
from torch import nn


def create_ema(model: nn.Module) -> nn.Module:
    """Create a frozen copy of a model for exponential averaging."""
    return copy.deepcopy(model).eval().requires_grad_(False)


@torch.no_grad()
def update_ema(ema: nn.Module, model: nn.Module, decay: float) -> None:
    """Average parameters and floating buffers; copy discrete state exactly."""
    for averaged, current in zip(
        ema.parameters(), model.parameters(), strict=True
    ):
        averaged.lerp_(current, 1 - decay)

    for averaged, current in zip(
        ema.buffers(), model.buffers(), strict=True
    ):
        if averaged.is_floating_point() or averaged.is_complex():
            averaged.lerp_(current, 1 - decay)
        else:
            averaged.copy_(current)