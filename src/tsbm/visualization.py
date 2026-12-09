"""Visualization of TSBM trajectories and distributions."""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from torch import Tensor, nn


def make_figure() -> tuple:
    fig, ax = plt.subplots(
        figsize=(12, 8),
        dpi=200,
        layout="constrained",
    )

    ax.tick_params(
        axis="both",
        labelsize=18,
        width=1.5,
        length=6,
    )

    ax.grid(alpha=0.2)

    return fig, ax


def plot_trajectories(
    paths: Tensor,
    times: Tensor,
    num_paths: int = 32,
) -> Figure:
    paths = paths[:num_paths].detach().float().cpu()
    times = times.detach().float().cpu()

    dimension = paths.shape[-1]

    fig, ax = make_figure()

    colors = plt.cm.viridis(
        np.linspace(0.1, 0.9, len(paths))
    )

    if dimension == 1:
        for path, color in zip(paths, colors):
            ax.plot(
                times,
                path[:, 0],
                color=color,
                linewidth=2,
                alpha=0.8,
            )

        ax.scatter(
            times[0].expand(len(paths)),
            paths[:, 0, 0],
            color="royalblue",
            edgecolors="white",
            linewidths=0.5,
            s=70,
            label="Source",
            zorder=5,
        )

        ax.scatter(
            times[-1].expand(len(paths)),
            paths[:, -1, 0],
            color="crimson",
            edgecolors="white",
            linewidths=0.5,
            s=70,
            label="Generated",
            zorder=5,
        )

        ax.set_xlabel("Time", fontsize=22)
        ax.set_ylabel("State", fontsize=22)
        ax.set_xlim(-0.04, 1.04)

    elif dimension == 2:
        for path, color in zip(paths, colors):
            ax.plot(
                path[:, 0],
                path[:, 1],
                color=color,
                linewidth=2,
                alpha=0.8,
            )

        ax.scatter(
            paths[:, 0, 0],
            paths[:, 0, 1],
            color="royalblue",
            s=70,
            label="Source",
            zorder=5,
        )

        ax.scatter(
            paths[:, -1, 0],
            paths[:, -1, 1],
            color="crimson",
            s=70,
            label="Generated",
            zorder=5,
        )

        ax.set_xlabel("x", fontsize=22)
        ax.set_ylabel("y", fontsize=22)
        ax.set_aspect("equal")

    else:
        plt.close(fig)

        raise ValueError(
            "Expected one- or two-dimensional trajectories"
        )

    ax.set_title(
        "Transport trajectories",
        fontsize=26,
    )

    ax.legend(fontsize=18)

    return fig


def gaussian_density(
    grid: np.ndarray,
    mean: float,
    variance: float,
) -> np.ndarray:
    return (
        np.exp(
            -(grid - mean) ** 2 / (2 * variance)
        )
        / math.sqrt(2 * math.pi * variance)
    )


def kernel_density(
    samples: np.ndarray,
    grid: np.ndarray,
    chunk_size: int = 2048,
) -> np.ndarray:
    samples = np.asarray(
        samples,
        dtype=np.float64,
    ).reshape(-1)

    if len(samples) == 0:
        raise ValueError("Empty sample")

    std = samples.std()

    bandwidth = max(
        std * len(samples) ** (-0.2),
        1e-6,
    )

    density = np.zeros_like(
        grid,
        dtype=np.float64,
    )

    for chunk in np.array_split(
        samples,
        math.ceil(len(samples) / chunk_size),
    ):
        distance = (
            grid[:, None] - chunk[None, :]
        ) / bandwidth

        density += np.exp(
            -0.5 * distance**2
        ).sum(axis=1)

    return density / (
        len(samples)
        * bandwidth
        * math.sqrt(2 * math.pi)
    )


def plot_distributions(
    source: Tensor,
    reference: Tensor,
    target: Tensor,
    generated: Tensor,
    gaussian_parameters: dict | None = None,
) -> Figure:
    dimension = source.shape[-1]

    source = source.detach().float().cpu().numpy()
    reference = reference.detach().float().cpu().numpy()
    target = target.detach().float().cpu().numpy()
    generated = generated.detach().float().cpu().numpy()

    datasets = (
        (
            source,
            "Source",
            "royalblue",
            ":",
        ),
        (
            reference,
            "Reference",
            "dimgray",
            "--",
        ),
        (
            target,
            "Tilted target",
            "forestgreen",
            "-",
        ),
        (
            generated,
            "Generated",
            "crimson",
            "-",
        ),
    )

    fig, ax = make_figure()

    if dimension == 1:
        fixed_samples = np.concatenate([
            source.flatten(),
            reference.flatten(),
            target.flatten(),
        ])

        lower = fixed_samples.min()
        upper = fixed_samples.max()

        padding = max(
            0.1 * (upper - lower),
            1e-3,
        )

        lower -= padding
        upper += padding

        grid = np.linspace(
            lower,
            upper,
            1024,
        )

        for samples, label, color, linestyle in datasets:
            if (
                gaussian_parameters is not None
                and label in gaussian_parameters
            ):
                mean, variance = gaussian_parameters[label]

                density = gaussian_density(
                    grid,
                    mean,
                    variance,
                )

            else:
                density = kernel_density(
                    samples,
                    grid,
                )

            ax.plot(
                grid,
                density,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=3.5,
            )

            if label == "Generated":
                ax.fill_between(
                    grid,
                    density,
                    color=color,
                    alpha=0.08,
                )

        outside_fraction = np.mean(
            (generated < lower)
            | (generated > upper)
        )

        if outside_fraction > 0:
            ax.text(
                0.02,
                0.98,
                f"Outside range: {outside_fraction:.2%}",
                transform=ax.transAxes,
                fontsize=16,
                verticalalignment="top",
            )

        ax.set_xlim(lower, upper)
        ax.set_ylim(bottom=0)

        ax.set_xlabel("State", fontsize=22)
        ax.set_ylabel("Probability density", fontsize=22)

    elif dimension == 2:
        for samples, label, color, _ in datasets:
            ax.scatter(
                samples[:2048, 0],
                samples[:2048, 1],
                color=color,
                label=label,
                s=15,
                alpha=0.5,
            )

        ax.set_xlabel("x", fontsize=22)
        ax.set_ylabel("y", fontsize=22)
        ax.set_aspect("equal")

    else:
        plt.close(fig)

        raise ValueError(
            "Expected one- or two-dimensional distributions"
        )

    ax.set_title(
        "Distribution matching",
        fontsize=26,
    )

    ax.legend(fontsize=18)

    return fig


@torch.no_grad()
def plot_image_trajectories(
    paths: Tensor,
    times: Tensor,
    source_decoder: nn.Module,
    target_decoder: nn.Module,
    num_paths: int = 6,
    num_frames: int = 7,
) -> Figure:
    paths = paths[:num_paths]

    indices = torch.linspace(
        0,
        paths.shape[1] - 1,
        min(num_frames, paths.shape[1]),
        device=paths.device,
    ).round().long()

    fig, axes = plt.subplots(
        len(paths),
        len(indices),
        figsize=(
            1.8 * len(indices),
            1.8 * len(paths),
        ),
        dpi=200,
        squeeze=False,
        layout="constrained",
    )

    for i, index in enumerate(indices.tolist()):
        decoder = (
            source_decoder
            if index == 0
            else target_decoder
        )

        images = decoder(
            paths[:, index],
        ).detach().float().clamp(0, 1).cpu()

        for j, image in enumerate(images):
            ax = axes[j, i]

            if image.ndim == 2:
                ax.imshow(
                    image,
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )

            elif image.shape[0] == 1:
                ax.imshow(
                    image[0],
                    cmap="gray",
                    vmin=0,
                    vmax=1,
                    interpolation="nearest",
                )

            else:
                ax.imshow(
                    image.permute(1, 2, 0),
                    interpolation="nearest",
                )

            ax.axis("off")

            if j == 0:
                ax.set_title(
                    f"t = {times[index].item():.2f}",
                    fontsize=18,
                )

    fig.suptitle(
        "Image transport trajectories",
        fontsize=26,
    )

    return fig