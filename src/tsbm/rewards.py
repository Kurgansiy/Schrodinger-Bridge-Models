"""Differentiable terminal rewards."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn


class ZeroReward(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.flatten(1).sum(dim=-1) * 0.0


class LinearReward(nn.Module):
    def __init__(self, alpha: float = 1.0) -> None:
        super().__init__()
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        return self.alpha * x[:, 0]


class QuadraticReward(nn.Module):
    def __init__(
        self,
        target: float,
        alpha: float = 1.0,
    ) -> None:
        super().__init__()

        self.target = target
        self.alpha = alpha

    def forward(self, x: Tensor) -> Tensor:
        return -self.alpha * (x[:, 0] - self.target).square()


class RedChromaReward(nn.Module):
    """Red chroma of RGB images normalized to [-1, 1]."""

    def forward(self, x: Tensor) -> Tensor:
        red, green, blue = x.unbind(dim=1)

        return (
            red - 0.5 * (green + blue)
        ).mean(dim=(-2, -1))


class StrokeThicknessReward(nn.Module):
    """Reward proximity to a target stroke thickness."""

    def __init__(
        self,
        target_width: float,
        normalization: float = 0.9935646,
        kappa_rgb: float = 20.0,
        kappa_mask: float = 40.0,
        foreground_threshold: float = 0.1,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()

        self.target_width = target_width
        self.normalization = normalization
        self.kappa_rgb = kappa_rgb
        self.kappa_mask = kappa_mask
        self.foreground_threshold = foreground_threshold
        self.eps = eps

        sobel_x = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-2.0, 0.0, 2.0],
                [-1.0, 0.0, 1.0],
            ]
        ) / 8.0

        sobel_y = sobel_x.T.contiguous()

        self.register_buffer(
            "sobel_x",
            sobel_x.reshape(1, 1, 3, 3),
        )

        self.register_buffer(
            "sobel_y",
            sobel_y.reshape(1, 1, 3, 3),
        )

    def foreground_mask(self, x: Tensor) -> Tensor:
        u = (x + 1.0) / 2.0

        weights = torch.softmax(
            self.kappa_rgb * u,
            dim=1,
        )

        intensity = (u * weights).sum(
            dim=1,
            keepdim=True,
        )

        return torch.sigmoid(
            self.kappa_mask
            * (intensity - self.foreground_threshold)
        )

    def stroke_width(self, x: Tensor) -> Tensor:
        mask = self.foreground_mask(x)

        area = mask.sum(dim=(1, 2, 3))

        padded = F.pad(
            mask,
            pad=(1, 1, 1, 1),
            mode="replicate",
        )

        dx = F.conv2d(
            padded,
            self.sobel_x.to(mask),
        )

        dy = F.conv2d(
            padded,
            self.sobel_y.to(mask),
        )

        perimeter = (
            dx.square() + dy.square() + self.eps
        ).sqrt().sum(dim=(1, 2, 3))

        return 2.0 * area / (perimeter + self.eps)

    def forward(self, x: Tensor) -> Tensor:
        width = self.stroke_width(x)

        return -(
            (width - self.target_width)
            / self.normalization
        ).square()


class DecodedReward(nn.Module):
    """Apply an image-space reward to decoded latent states."""

    def __init__(
        self,
        decoder: nn.Module,
        reward: nn.Module,
    ) -> None:
        super().__init__()

        self.decoder = decoder.requires_grad_(False).eval()
        self.reward = reward.requires_grad_(False).eval()

    def train(self, mode: bool = True):
        super().train(mode)

        self.decoder.eval()
        self.reward.eval()

        return self

    def forward(self, x: Tensor) -> Tensor:
        image = self.decoder(x)
        image = 2.0 * image - 1.0

        return self.reward(image)