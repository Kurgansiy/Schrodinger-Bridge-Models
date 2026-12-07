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
) -> tuple[Tensor, Tensor]:
    _, paths = sample_sde(
        model,
        initial,
        variance,
        direction="f",
        steps=steps,
        chunk=len(initial),
        return_path=True,
        generator=generator,
        omit_final_noise=omit_final_noise,
        preserve_dtype=True,
    )

    times = torch.linspace(
        0,
        1,
        steps + 1,
        device=paths.device,
        dtype=paths.dtype,
    )

    return paths, times
