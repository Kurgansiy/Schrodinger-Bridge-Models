"""Trajectory replay buffer for TSBM."""

import torch
from torch import Tensor


class ReplayBuffer:
    def __init__(
        self,
        paths: Tensor,
        adjoints: Tensor | None = None,
        times: Tensor | None = None,
    ) -> None:
        if paths.ndim not in (3, 4):
            raise ValueError(
                "Expected paths of shape (B, T, D) "
                "or (B, M, T, D)"
            )

        if adjoints is not None and paths.shape != adjoints.shape:
            raise ValueError(
                "Paths and adjoints must have equal shapes"
            )

        if times is None:
            raise ValueError("Time grid is required")

        if times.ndim != 1 or times.numel() != paths.shape[-2]:
            raise ValueError("Invalid time grid")

        if times.numel() < 2 or paths.shape[0] == 0:
            raise ValueError("Empty trajectory buffer")

        if paths.ndim == 4 and paths.shape[1] == 0:
            raise ValueError("Empty trajectory group")

        self.paths = paths.detach()
        self.adjoints = (
            adjoints.detach()
            if adjoints is not None
            else None
        )
        self.times = times.detach()

    def __len__(self) -> int:
        return self.paths.shape[0]

    def sample_indices(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> Tensor:
        return torch.randint(
            len(self),
            (batch_size,),
            generator=generator,
            device=self.paths.device,
        )

    def sample_paths(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor]:
        """Sample complete trajectories or trajectory groups."""

        indices = self.sample_indices(
            batch_size,
            generator,
        )

        return self.paths[indices], self.times

    def sample(
        self,
        batch_size: int,
        generator: torch.Generator,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample flattened states and adjoints for AM."""

        if self.adjoints is None:
            raise ValueError("Adjoints are required for AM")

        if self.paths.ndim != 3:
            raise ValueError("AM expects ungrouped trajectories")

        indices = self.sample_indices(
            batch_size,
            generator,
        )

        x = self.paths[indices, :-1].flatten(0, 1)
        a = self.adjoints[indices, :-1].flatten(0, 1)
        t = self.times[:-1].repeat(batch_size).unsqueeze(-1)

        return x, t, a