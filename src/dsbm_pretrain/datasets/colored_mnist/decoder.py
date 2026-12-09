"""Differentiable counterpart of the baseline's fixed NumPy latent decoder."""

import json
from pathlib import Path

import torch
from torch import Tensor, nn

from dsbm_pretrain.datasets.colored_mnist.data_utils import _autoencoder


class LatentDecoder(nn.Module):
    """Decode (..., 10) whitened shape/hue latents to RGB images in [0, 1].

    Shape coordinates occupy the first eight entries; the last two encode
    sqrt(2) * (cos(hue), sin(hue)). Domain 1 is the target domain. The frozen
    autoencoder remains in evaluation mode, while input gradients are retained.
    """

    def __init__(self, assets: str | Path, domain: int = 1) -> None:
        super().__init__()
        if domain not in (0, 1):
            raise ValueError("Domain must be 0 (source) or 1 (target)")
        assets = Path(assets)
        self.domain = domain
        self.model = _autoencoder(assets).requires_grad_(False)
        key = "target" if domain else "source"
        whitening = json.loads((assets / "whitening.json").read_text())[key]
        # The reference performs unwhitening in NumPy float64 before decoding
        # in float32; preserve that rounding convention for checkpoint parity.
        self.register_buffer("mean", torch.tensor(whitening["mean"], dtype=torch.float64))
        self.register_buffer("cholesky", torch.tensor(whitening["cholesky"], dtype=torch.float64))
        self.train(False)

    def train(self, mode: bool = True) -> "LatentDecoder":
        super().train(False)
        return self

    def forward(self, latent: Tensor) -> Tensor:
        if latent.ndim < 2 or latent.shape[-1] != 10 or latent.numel() == 0:
            raise ValueError("Expected nonempty (..., 10) latents")
        if not latent.is_floating_point() or not torch.isfinite(latent).all():
            raise ValueError("Latents must be finite floating point values")
        flat = latent.reshape(-1, 10)
        shape = flat[:, :8].to(self.cholesky.dtype) @ self.cholesky.T + self.mean
        mask = self.model.decode(shape.to(self.model.fc.weight.dtype), self.domain)

        cosine, sine = flat[:, -2], flat[:, -1]
        # Hue is undefined at the origin. For coordinates both below 1e-8 use a constant
        # red (hue zero) fallback, with zero hue gradient. Both atan2 arguments
        # are made safe before evaluation so its backward never sees (0, 0).
        near_origin = torch.maximum(cosine.abs(), sine.abs()) < 1e-8
        safe_cosine = torch.where(near_origin, torch.ones_like(cosine), cosine)
        safe_sine = torch.where(near_origin, torch.zeros_like(sine), sine)
        hue = torch.rad2deg(torch.atan2(safe_sine, safe_cosine)).remainder(360)
        position = hue / 60
        fraction = position.remainder(1)
        sector = position.floor().long().remainder(6)
        zero, one = torch.zeros_like(fraction), torch.ones_like(fraction)
        colors = torch.stack(
            [
                torch.stack([one, fraction, zero], dim=1),
                torch.stack([1 - fraction, one, zero], dim=1),
                torch.stack([zero, one, fraction], dim=1),
                torch.stack([zero, 1 - fraction, one], dim=1),
                torch.stack([fraction, zero, one], dim=1),
                torch.stack([one, zero, 1 - fraction], dim=1),
            ],
            dim=1,
        )
        rgb = colors.gather(1, sector[:, None, None].expand(-1, 1, 3)).squeeze(1)
        return (mask * rgb.to(mask.dtype)[:, :, None, None]).reshape(*latent.shape[:-1], 3, 32, 32)
