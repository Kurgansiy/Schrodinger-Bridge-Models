"""Read official MNIST IDX files, verifying downloaded content by checksum."""

import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def read_file(root, name, download):
    path = root / name
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"Prepare MNIST first or enable download: {path}")
        content = urllib.request.urlopen(
            f"https://ossci-datasets.s3.amazonaws.com/mnist/{name}",
            timeout=60,
        ).read()
    else:
        content = path.read_bytes()
    if hashlib.md5(content).hexdigest() != FILES[name]:
        raise ValueError(f"MNIST checksum mismatch: {path}")
    if not path.exists():
        root.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return gzip.decompress(content)


class PixelMNIST(Dataset):
    def __init__(self, root, split="train", download=False, limit=None, seed=42):
        if split not in ("train", "validation"):
            raise ValueError("split must be train or validation")
        prefix = "train" if split == "train" else "t10k"
        images = read_file(Path(root), f"{prefix}-images-idx3-ubyte.gz", download)
        labels = read_file(Path(root), f"{prefix}-labels-idx1-ubyte.gz", download)
        magic, count, height, width = struct.unpack(">IIII", images[:16])
        label_magic, label_count = struct.unpack(">II", labels[:8])
        if (magic, height, width, label_magic, label_count) != (2051, 28, 28, 2049, count):
            raise ValueError("Invalid MNIST IDX headers")
        pixels = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, 784)
        digits = np.frombuffer(labels, dtype=np.uint8, offset=8)
        generator = torch.Generator().manual_seed(seed)
        marginals = []
        for digit in (3, 2):
            selected = torch.from_numpy(pixels[digits == digit].copy())
            if limit is not None:
                if limit < 1:
                    raise ValueError("limit must be positive")
                selected = selected[torch.randperm(len(selected), generator=generator)[:limit]]
            marginals.append(selected.float().div(127.5).sub(1))
        self.source, self.target = marginals

    def __len__(self):
        return 1

    def __getitem__(self, index):
        if index != 0:
            raise IndexError(index)
        return self.source, self.target


def build_dataloader(dataset):
    return DataLoader(dataset, batch_size=None)
