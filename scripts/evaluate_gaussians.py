"""Evaluate sampling and numerical integration against the exact bridge."""

from pathlib import Path

import hydra
import torch
from hydra.utils import to_absolute_path
from omegaconf import DictConfig
from torch import Tensor, nn
from torch.utils.tensorboard import SummaryWriter

from dsbm_pretrain.datasets.gaussians.data_utils import GaussianBridge
from dsbm_pretrain.metrics import (
    cross_covariance,
    gaussian_kl,
    sliced_w2_squared,
)
from dsbm_pretrain.sampling.sampling import sample_sde


class AnalyticalDrift(nn.Module):
    """Expose the exact drift using the learned model's parameterization."""

    def __init__(
        self,
        bridge: GaussianBridge,
        direction: str,
    ) -> None:
        super().__init__()

        self.bridge = bridge
        self.direction = direction

        self.register_buffer(
            "variance",
            torch.tensor(bridge.variance),
        )

    def forward(self, x: Tensor, t: Tensor) -> Tensor:
        drift = self.bridge.drift(
            x,
            t,
            self.direction,
        )

        remaining = (
            1 - t if self.direction == "f" else t
        )

        return drift * remaining.sqrt() / self.variance.sqrt()


def sample_exact(
    bridge: GaussianBridge,
    initial: Tensor,
    direction: str,
    generator: torch.Generator,
) -> Tensor:
    """Sample endpoints from the exact conditional distribution."""
    c = bridge.cross_covariance

    if direction == "f":
        mean = (
            bridge.mean1
            + c / bridge.variance0 * (initial - bridge.mean0)
        )
        variance = bridge.variance * c / bridge.variance0

    elif direction == "b":
        mean = (
            bridge.mean0
            + c / bridge.variance1 * (initial - bridge.mean1)
        )
        variance = bridge.variance * c / bridge.variance1

    else:
        raise ValueError(direction)

    noise = torch.randn(
        initial.shape,
        generator=generator,
        dtype=initial.dtype,
        device=initial.device,
    )

    return mean + variance**0.5 * noise


def evaluate(
    bridge: GaussianBridge,
    initial: Tensor,
    generated: Tensor,
    reference_x0: Tensor,
    reference_x1: Tensor,
    direction: str,
    projections: int,
    seed: int,
) -> dict[str, float]:
    """Compute the same analytical metrics as GaussianEvaluation."""

    if direction == "f":
        x0, x1 = initial, generated
        reference = reference_x1
        mean = bridge.mean1
        variance = bridge.variance1

    elif direction == "b":
        x0, x1 = generated, initial
        reference = reference_x0
        mean = bridge.mean0
        variance = bridge.variance0

    else:
        raise ValueError(direction)

    coupling = torch.cat([x0, x1], dim=-1)

    reference_coupling = torch.cat(
        [reference_x0, reference_x1],
        dim=-1,
    )

    covariance = cross_covariance(x0, x1).item()

    return {
        f"analytical_drift/{direction}_mse": 0.0,

        f"analytical_marginal/{direction}_kl": gaussian_kl(
            generated,
            reference_mean=torch.tensor(
                [mean], dtype=torch.float64
            ),
            reference_covariance=torch.tensor(
                [[variance]], dtype=torch.float64
            ),
        ),

        f"analytical_marginal/{direction}_w2_squared": (
            sliced_w2_squared(
                generated,
                reference,
                seed=seed,
                projections=projections,
            )
        ),

        f"analytical_coupling/{direction}_kl": gaussian_kl(
            coupling,
            bridge.coupling_mean,
            bridge.coupling_covariance,
        ),

        f"analytical_coupling/{direction}_sw2_squared": (
            sliced_w2_squared(
                coupling,
                reference_coupling,
                seed=seed,
                projections=projections,
            )
        ),

        f"analytical_coupling/{direction}_cross_covariance": (
            covariance
        ),

        f"analytical_coupling/{direction}_cross_covariance_error": (
            abs(covariance - bridge.cross_covariance)
        ),
    }


def log_metrics(
    writer: SummaryWriter,
    metrics: dict[str, float],
    num_epochs: int,
    steps_per_projection: int,
) -> None:
    for epoch in range(min(num_epochs, 30)):
        global_step = (
            2 * steps_per_projection * (epoch + 1) - 1
        )

        for name, value in metrics.items():
            writer.add_scalar(
                name,
                value,
                global_step=global_step,
            )


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="dsbm/gaussians",
)
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(cfg.threads)

    bridge = GaussianBridge(
        mean0=cfg.data.train.mean0,
        variance0=cfg.data.train.variance0,
        mean1=cfg.data.train.mean1,
        variance1=cfg.data.train.variance1,
        variance=cfg.algorithm.variance,
    )

    evaluation = cfg.callbacks.gaussian_evaluation

    num_samples = evaluation.num_samples
    seed = evaluation.seed
    projections = evaluation.projections

    generator = torch.Generator().manual_seed(seed)

    # Reproduce the reference samples used by GaussianEvaluation.

    times = evaluation.time_min + (
        1 - 2 * evaluation.time_min
    ) * torch.rand(
        (num_samples, 1),
        generator=generator,
    )

    bridge.sample_marginal(times, generator)

    reference_x0, reference_x1 = bridge.sample_coupling(
        num_samples,
        generator,
    )

    reference_x0 = reference_x0.float()
    reference_x1 = reference_x1.float()

    output_dir = Path(
        to_absolute_path(cfg.output_dir)
    ) / "baselines"

    output_dir.mkdir(parents=True, exist_ok=True)

    exact_metrics = {}
    numerical_metrics = {}

    for direction in ("f", "b"):
        initial = (
            reference_x0
            if direction == "f"
            else reference_x1
        )

        # Exact conditional sampling.

        exact_samples = sample_exact(
            bridge=bridge,
            initial=initial,
            direction=direction,
            generator=generator,
        )

        exact_metrics.update(
            evaluate(
                bridge=bridge,
                initial=initial,
                generated=exact_samples,
                reference_x0=reference_x0,
                reference_x1=reference_x1,
                direction=direction,
                projections=projections,
                seed=seed,
            )
        )

        # Numerical integration of the exact drift.

        model = AnalyticalDrift(
            bridge,
            direction,
        ).eval()

        with torch.no_grad():
            numerical_samples = sample_sde(
                model,
                initial,
                variance=bridge.variance,
                direction=direction,
                steps=cfg.algorithm.validation_sde_steps,
                seed=seed,
            )

        numerical_metrics.update(
            evaluate(
                bridge=bridge,
                initial=initial,
                generated=numerical_samples,
                reference_x0=reference_x0,
                reference_x1=reference_x1,
                direction=direction,
                projections=projections,
                seed=seed,
            )
        )

    # TensorBoard logging.

    with (
        SummaryWriter(
            log_dir=str(output_dir / "analytical_exact")
        ) as exact_writer,
        SummaryWriter(
            log_dir=str(output_dir / "analytical_numerical")
        ) as numerical_writer,
    ):
        log_metrics(
            exact_writer,
            exact_metrics,
            cfg.training.cycles,
            cfg.algorithm.steps_per_projection,
        )

        log_metrics(
            numerical_writer,
            numerical_metrics,
            cfg.training.cycles,
            cfg.algorithm.steps_per_projection,
        )

    # Terminal summary.

    print(
        f"\nAnalytical cross-covariance: "
        f"{bridge.cross_covariance:.8f}\n"
    )

    print(
        f"{'Metric':58s}"
        f"{'Exact':>14s}"
        f"{'Numerical':>14s}"
    )

    print("-" * 86)

    for name in exact_metrics:
        print(
            f"{name:58s}"
            f"{exact_metrics[name]:14.8f}"
            f"{numerical_metrics[name]:14.8f}"
        )

    print(f"\nTensorBoard logs: {output_dir}")


if __name__ == "__main__":
    main()