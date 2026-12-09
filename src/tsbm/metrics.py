"""Evaluation metrics for tilted Schrödinger bridges."""

import torch
import torch.nn.functional as F
from torch import Tensor


def wasserstein_1(
    prediction: Tensor,
    target: Tensor,
) -> float:
    prediction = prediction.flatten().sort().values
    target = target.flatten().sort().values

    if prediction.numel() != target.numel():
        raise ValueError("Expected equally sized samples")

    return (prediction - target).abs().mean().item()


def total_variation(
    prediction: Tensor,
    target: Tensor,
    bins: int = 100,
) -> float:
    prediction = prediction.flatten()
    target = target.flatten()

    lower = target.min().item()
    upper = target.max().item()

    if lower == upper:
        return (prediction != lower).float().mean().item()

    edges = torch.linspace(
        lower,
        upper,
        bins + 1,
        device=target.device,
        dtype=target.dtype,
    )

    p_indices = torch.bucketize(prediction, edges)
    q_indices = torch.bucketize(target, edges)

    p = torch.bincount(
        p_indices,
        minlength=bins + 2,
    ).float()

    q = torch.bincount(
        q_indices,
        minlength=bins + 2,
    ).float()

    p = p / p.sum()
    q = q / q.sum()

    return (0.5 * (p - q).abs().sum()).item()


def transport_cost(
    source: Tensor,
    generated: Tensor,
) -> float:
    return (
        (generated - source)
        .flatten(1)
        .norm(dim=-1)
        .mean()
        .item()
    )


def foreground_mask(
    images: Tensor,
    kappa_rgb: float = 20.0,
    kappa_mask: float = 40.0,
    threshold: float = 0.1,
) -> Tensor:
    weights = torch.softmax(kappa_rgb * images, dim=1)

    intensity = (images * weights).sum(
        dim=1,
        keepdim=True,
    )

    return torch.sigmoid(
        kappa_mask * (intensity - threshold)
    )


def stroke_thickness(
    images: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    mask = foreground_mask(images)

    sobel_x = images.new_tensor([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1],
    ]).reshape(1, 1, 3, 3) / 8

    sobel_y = sobel_x.transpose(-1, -2)

    padded = F.pad(
        mask,
        (1, 1, 1, 1),
        mode="replicate",
    )

    dx = F.conv2d(padded, sobel_x)
    dy = F.conv2d(padded, sobel_y)

    area = mask.sum(dim=(1, 2, 3))

    perimeter = (
        dx.square() + dy.square() + eps
    ).sqrt().sum(dim=(1, 2, 3))

    return 2 * area / (perimeter + eps)


def foreground_hue(
    images: Tensor,
    eps: float = 1e-8,
) -> Tensor:
    r, g, b = images.unbind(dim=1)

    maximum = images.amax(dim=1)
    minimum = images.amin(dim=1)

    chroma = maximum - minimum
    denominator = chroma.clamp_min(eps)

    hue = torch.where(
        maximum == r,
        ((g - b) / denominator).remainder(6),
        torch.where(
            maximum == g,
            (b - r) / denominator + 2,
            (r - g) / denominator + 4,
        ),
    )

    angle = hue * (torch.pi / 3)
    saturation = chroma / maximum.clamp_min(eps)

    weights = (
        foreground_mask(images).squeeze(1)
        * saturation
        * chroma
    )

    sine = (weights * angle.sin()).sum(dim=(1, 2))
    cosine = (weights * angle.cos()).sum(dim=(1, 2))

    result = torch.rad2deg(
        torch.atan2(sine, cosine)
    ).remainder(360)

    valid = (
        weights.sum(dim=(1, 2)) > eps
    ) & (
        sine.square() + cosine.square() > eps**2
    )

    return torch.where(valid, result, torch.nan)


def hue_error(
    prediction: Tensor,
    target: Tensor,
) -> Tensor:
    return (
        (prediction - target + 180).remainder(360) - 180
    ).abs()