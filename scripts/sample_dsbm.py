"""Load legacy or Lightning bridge weights and save conditional samples."""

import logging
from pathlib import Path

import hydra
import numpy as np
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf

from dsbm_pretrain.datasets.colored_mnist.data_utils import decode_latents
from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.sampling.sampling import load_weights, sample_sde
from dsbm_pretrain.visualization import save_image_comparison, save_point_comparison

logger = logging.getLogger(__name__)


def load_initial_points(
    input_path: Path,
    direction: str,
    num_points: int,
    dimension: int,
) -> torch.Tensor:
    if input_path.suffix == ".npz":
        key = "source" if direction == "f" else "target"

        with np.load(input_path) as data:
            points = data[key][:num_points]
    else:
        points = np.load(input_path)[:num_points]

    if points.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {points.shape}")

    if points.shape[1] != dimension:
        raise ValueError(f"Expected dimension {dimension}, got {points.shape[1]}")

    if len(points) == 0:
        raise ValueError("No initial points provided")

    if not np.isfinite(points).all():
        raise ValueError("Initial points must be finite")

    return torch.as_tensor(points, dtype=torch.float32)


def format_sampling_results(
    initial_points: torch.Tensor,
    sampled: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
    num_samples_per_point: int,
) -> dict[str, np.ndarray]:
    num_points, dimension = initial_points.shape

    results = {
        "queries": initial_points.numpy(),
    }

    if isinstance(sampled, tuple):
        endpoints, trajectories = sampled

        results["trajectories"] = trajectories.reshape(
            num_points,
            num_samples_per_point,
            -1,
            dimension,
        ).numpy()
    else:
        endpoints = sampled

    results["samples"] = endpoints.reshape(
        num_points,
        num_samples_per_point,
        dimension,
    ).numpy()

    return results


@hydra.main(version_base="1.3", config_path="../configs", config_name="dsbm/swiss_roll")
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(cfg.threads)
    sampling = cfg.sampling

    if min(sampling.queries, sampling.draws, sampling.steps) < 1:
        raise ValueError("Queries, draws and integration steps must be positive")

    model = DriftNet(cfg.model.dimension, cfg.model.width)
    load_weights(model, to_absolute_path(sampling.checkpoint), sampling.direction)
    model.eval()

    initial_points = load_initial_points(
        input_path=Path(to_absolute_path(sampling.input_path)),
        direction=sampling.direction,
        num_points=sampling.queries,
        dimension=cfg.model.dimension,
    )

    batched_initial_points = initial_points.repeat_interleave(sampling.draws, dim=0)

    sampled = sample_sde(
        model,
        batched_initial_points,
        cfg.algorithm.variance,
        direction=sampling.direction,
        steps=sampling.steps,
        seed=sampling.seed,
        return_path=sampling.save_trajectories,
    )

    results = format_sampling_results(
        initial_points=initial_points,
        sampled=sampled,
        num_samples_per_point=sampling.draws,
    )

    if sampling.decode_rgb:
        assets = to_absolute_path(cfg.data.color_assets)
        output_domain = 1 if sampling.direction == "f" else 0
        results["rgb"] = decode_latents(
            results["samples"],
            assets,
            domain=output_domain,
        )
        results["input_rgb"] = decode_latents(
            results["queries"],
            assets,
            domain=1 - output_domain,
        )

    output_dir = Path(to_absolute_path(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)

    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)
    np.savez_compressed(output_dir / "samples.npz", **results)

    comparison = output_dir / "comparison.png"
    if sampling.decode_rgb:
        save_image_comparison(results["input_rgb"], results["rgb"], comparison)
        logger.info("Comparison: %s", comparison)
    elif cfg.model.dimension == 2:
        save_point_comparison(results["queries"], results["samples"], comparison)
        logger.info("Comparison: %s", comparison)

    logger.info("Samples: %s", output_dir / "samples.npz")


if __name__ == "__main__":
    main()
