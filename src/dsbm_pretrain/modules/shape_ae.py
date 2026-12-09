"""The fixed Color MNIST shape autoencoder, with original checkpoint keys."""

import torch
from torch import Tensor, nn


class ShapeAE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1),
            nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(1024, 8),
        )
        self.fc = nn.Linear(10, 1024)
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (64, 4, 4)),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1),
            nn.SiLU(),
            nn.ConvTranspose2d(16, 1, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, z: Tensor, domain: int) -> Tensor:
        domain_ids = torch.full((len(z),), domain, dtype=torch.long, device=z.device)
        domain_code = torch.nn.functional.one_hot(domain_ids, 2).to(z.dtype)
        return self.decoder(self.fc(torch.cat([z, domain_code], dim=1)))

    def forward(self, x: Tensor, domain: int) -> Tensor:
        return self.decode(self.encode(x), domain)
