"""Dataset and dataloader for dynamic endpoint couplings."""

from collections.abc import Iterator

import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset

from dsbm_pretrain.sampling.coupling import EmpiricalCoupling


class CouplingDataset(IterableDataset):
    """Yield batches from the current empirical coupling."""

    def __init__(
        self,
        coupling: EmpiricalCoupling,
        batch_size: int,
        num_batches: int,
        generator: torch.Generator,
    ) -> None:
        super().__init__()

        self.coupling = coupling
        self.batch_size = batch_size
        self.num_batches = num_batches
        self.generator = generator

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[tuple[Tensor, Tensor]]:
        for _ in range(self.num_batches):
            yield self.coupling.sample(
                self.batch_size,
                self.generator,
            )


def build_coupling_dataloader(
    coupling: EmpiricalCoupling,
    batch_size: int,
    num_batches: int,
    generator: torch.Generator,
    seed: int,
) -> DataLoader:
    dataset = CouplingDataset(
        coupling=coupling,
        batch_size=batch_size,
        num_batches=num_batches,
        generator=generator,
    )

    return DataLoader(
        dataset,
        batch_size=None,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )