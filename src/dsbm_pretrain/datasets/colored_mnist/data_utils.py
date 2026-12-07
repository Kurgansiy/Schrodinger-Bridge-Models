"""The baseline's fixed shape/color representation, independent of training."""

import colorsys
import json
from pathlib import Path

import numpy as np
import torch

from dsbm_pretrain.modules.shape_ae import ShapeAE


def colorize(mask: np.ndarray, hue: np.ndarray) -> np.ndarray:
    """Color grayscale masks using canonical HSV hue in degrees."""
    mask = np.asarray(mask, dtype=np.float32)
    hue = np.asarray(hue) % 360
    fraction = (hue / 60) % 1
    sector = np.floor(hue / 60).astype(int) % 6
    rgb = np.zeros((len(hue), 3), dtype=np.float32)
    for index in range(6):
        selected = sector == index
        value = fraction[selected]
        zeros = np.zeros(len(value))
        ones = np.ones(len(value))
        channels = [
            (ones, value, zeros),
            (1 - value, ones, zeros),
            (zeros, ones, value),
            (zeros, 1 - value, ones),
            (value, zeros, ones),
            (ones, zeros, 1 - value),
        ]
        rgb[selected] = np.stack(channels[index], axis=1)
    return mask[:, None] * rgb[:, :, None, None]


def _autoencoder(assets: Path) -> ShapeAE:
    model = ShapeAE()
    model.load_state_dict(
        torch.load(assets / "shape_autoencoder.pt", weights_only=True, map_location="cpu")
    )
    return model.eval()


@torch.no_grad()
def encode_rgb(rgb: np.ndarray, assets: str | Path) -> np.ndarray:
    """Encode source-domain RGB N×3×32×32 in [0,1] into N×10 latents."""
    rgb = np.asarray(rgb, dtype=np.float32)
    if rgb.ndim != 4 or rgb.shape[1:] != (3, 32, 32) or len(rgb) == 0:
        raise ValueError("Expected nonempty RGB images with shape (N, 3, 32, 32)")
    if not np.isfinite(rgb).all() or rgb.min() < 0 or rgb.max() > 1:
        raise ValueError("RGB values must be finite and in [0, 1]")
    assets = Path(assets)
    mean_rgb = rgb.astype(float).mean(axis=(-1, -2))
    hue = np.array([360 * colorsys.rgb_to_hsv(*value)[0] for value in mean_rgb])
    masks = torch.tensor(rgb.max(1)[:, None])
    raw = _autoencoder(assets).encode(masks).numpy()
    whitening = json.loads((assets / "whitening.json").read_text())["source"]
    cholesky = np.array(whitening["cholesky"])
    centered_shape = raw - np.array(whitening["mean"])
    shape = np.linalg.solve(cholesky, centered_shape.T).T
    phase = np.deg2rad(hue)
    return np.column_stack([shape, np.sqrt(2) * np.cos(phase), np.sqrt(2) * np.sin(phase)])


@torch.no_grad()
def decode_latents(latent: np.ndarray, assets: str | Path, domain: int = 1) -> np.ndarray:
    """Decode (..., 10) latents into (..., 3, 32, 32); domain 1 is target."""
    latent = np.asarray(latent)
    if latent.ndim < 2 or latent.shape[-1] != 10 or latent.size == 0:
        raise ValueError("Expected nonempty (..., 10) latents")
    if domain not in (0, 1) or not np.isfinite(latent).all():
        raise ValueError("Invalid domain or nonfinite latents")
    assets = Path(assets)
    flat = latent.reshape(-1, 10)
    model = _autoencoder(assets)
    key = "target" if domain else "source"
    whitening = json.loads((assets / "whitening.json").read_text())[key]
    cholesky = np.array(whitening["cholesky"])
    raw = flat[:, :8] @ cholesky.T + np.array(whitening["mean"])
    masks = []
    for start in range(0, len(raw), 256):
        batch = torch.tensor(raw[start : start + 256], dtype=torch.float32)
        decoded = model.decode(batch, domain).numpy()[:, 0]
        masks.append(decoded)
    hue = np.rad2deg(np.arctan2(flat[:, -1], flat[:, -2])) % 360
    return colorize(np.concatenate(masks), hue).reshape(*latent.shape[:-1], 3, 32, 32)
