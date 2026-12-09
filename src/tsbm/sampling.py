"""SDE trajectory sampling for TSBM."""

import torch
from torch import Tensor, nn

from dsbm_pretrain.dynamics import Variance
from dsbm_pretrain.sampling.sampling import sample_sde


@torch.no_grad()
def sample_paths(
    model: nn.Module,
    initial: Tensor,
    variance: Variance,
    steps: int,
    generator: torch.Generator,
    omit_final_noise: bool = False,
    direction: str = "f",
    trajectories_per_source: int = 1,
) -> tuple[Tensor, Tensor]:
    if direction not in ("f", "b"):
        raise ValueError(f"Unknown direction: {direction}")

    if trajectories_per_source < 1:
        raise ValueError("Expected at least one trajectory per source")

    batch_size = len(initial)

    if trajectories_per_source > 1:
        initial = initial.repeat_interleave(
            trajectories_per_source,
            dim=0,
        )

    _, paths = sample_sde(
        model,
        initial,
        variance,
        direction=direction,
        steps=steps,
        chunk=len(initial),
        return_path=True,
        generator=generator,
        omit_final_noise=omit_final_noise,
        preserve_dtype=True,
    )

    if direction == "b":
        paths = paths.flip(dims=(1,))

    times = torch.linspace(
        0,
        1,
        steps + 1,
        device=paths.device,
        dtype=paths.dtype,
    )

    if trajectories_per_source > 1:
        paths = paths.reshape(
            batch_size,
            trajectories_per_source,
            steps + 1,
            -1,
        )

    return paths, times