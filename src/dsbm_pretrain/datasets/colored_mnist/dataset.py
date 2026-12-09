"""Colored MNIST dataset and dataloader."""

from pathlib import Path

from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from dsbm_pretrain.datasets.marginals import load_marginals


class ColoredMNISTDataset(Dataset):
    def __init__(self, path: str | Path) -> None:
        marginals = load_marginals(path)

        self.source = marginals.source
        self.target = marginals.target

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> tuple[Tensor, Tensor]:
        if index != 0:
            raise IndexError(index)

        return self.source, self.target


def build_dataset(path: str | Path) -> ColoredMNISTDataset:
    return ColoredMNISTDataset(path)


def build_dataloader(dataset: ColoredMNISTDataset) -> DataLoader:
    return DataLoader(dataset, batch_size=None)