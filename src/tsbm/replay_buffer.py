"""Replay buffer for controller matching."""

import torch
from torch import Tensor


class ReplayBuffer:
    def __init__(
        self,
        paths: Tensor,
        adjoints: Tensor,
        times: Tensor,
    ) -> None:
        if paths.ndim != 3:
            raise ValueError("Expected paths of shape (B, T, D)")

        if paths.shape != adjoints.shape:
            raise ValueError("Paths and adjoints must have equal shapes")

        if times.ndim != 1 or times.numel() != paths.shape[1]:
            raise ValueError("Invalid time grid")

        if times.numel() < 2 or paths.shape[0] == 0:
            raise ValueError("Empty trajectory buffer")

        self.paths = paths.detach()
        self.adjoints = adjoints.detach()
        self.times = times.detach()

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample trajectories and flatten their left time nodes."""

        indices = torch.randint(
            self.paths.shape[0],
            (batch_size,),
            generator=generator,
            device=self.paths.device,
        )

        x = self.paths[indices, :-1].flatten(0, 1)
        a = self.adjoints[indices, :-1].flatten(0, 1)
        t = self.times[:-1].repeat(batch_size).unsqueeze(-1)

        return x, t, a