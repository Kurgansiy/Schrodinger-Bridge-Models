"""Independent Gaussian marginals for bridge training."""

import math

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset


class GaussianDataset(Dataset):
    def __init__(
        self,
        mean0: float,
        variance0: float,
        mean1: float,
        variance1: float,
        num_samples: int,
        seed: int,
    ) -> None:
        if num_samples < 1:
            raise ValueError("Number of samples must be positive")

        if min(variance0, variance1) <= 0:
            raise ValueError("Variances must be positive")

        generator = torch.Generator().manual_seed(seed)

        self.source = mean0 + math.sqrt(variance0) * torch.randn(
            (num_samples, 1),
            generator=generator,
        )

        self.target = mean1 + math.sqrt(variance1) * torch.randn(
            (num_samples, 1),
            generator=generator,
        )

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index != 0:
            raise IndexError(index)

        return self.source, self.target


def build_dataset(
    mean0: float,
    variance0: float,
    mean1: float,
    variance1: float,
    num_samples: int,
    seed: int,
) -> GaussianDataset:
    return GaussianDataset(
        mean0=mean0,
        variance0=variance0,
        mean1=mean1,
        variance1=variance1,
        num_samples=num_samples,
        seed=seed,
    )


def build_dataloader(dataset: GaussianDataset) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=None,
        shuffle=False,
        num_workers=0,
    )