"""PNG comparisons of sampling inputs and their generated outputs."""

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def save_image_comparison(inputs: np.ndarray, samples: np.ndarray, path: str | Path) -> None:
    """Show up to eight decoded inputs and four draws per input.

    Inputs have shape (N, 3, H, W), samples (N, draws, 3, H, W).
    The first column is a reconstruction of the input latent, not raw RGB.
    """
    count = min(len(inputs), 8)
    draws = min(samples.shape[1], 4)
    figure = Figure(figsize=(2 * (draws + 1), 2 * count), layout="constrained")
    axes = figure.subplots(count, draws + 1, squeeze=False)

    for row in range(count):
        images = [inputs[row], *samples[row, :draws]]
        for column, image in enumerate(images):
            axis = axes[row, column]
            axis.imshow(np.clip(image.transpose(1, 2, 0), 0, 1), interpolation="nearest")
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                title = "Before (decoded)" if column == 0 else f"After: draw {column}"
                axis.set_title(title)
        axes[row, 0].set_ylabel(f"Input {row + 1}")

    figure.savefig(path, dpi=150)


def save_point_comparison(inputs: np.ndarray, samples: np.ndarray, path: str | Path) -> None:
    """Show up to eight 2D queries and their conditional output clouds."""
    count = min(len(inputs), 8)
    columns = min(count, 4)
    rows = (count + columns - 1) // columns
    figure = Figure(figsize=(4 * columns, 4 * rows), layout="constrained")
    axes = figure.subplots(rows, columns, squeeze=False, sharex=True, sharey=True)

    for index, axis in enumerate(axes.flat):
        if index >= count:
            axis.set_visible(False)
            continue
        axis.scatter(*samples[index].T, s=22, alpha=0.6, label="After")
        axis.scatter(*inputs[index], s=70, marker="x", color="tab:red", label="Before")
        axis.set_title(f"Input {index + 1}")
        axis.set_aspect("equal", adjustable="box")
        axis.legend()

    figure.savefig(path, dpi=150)
