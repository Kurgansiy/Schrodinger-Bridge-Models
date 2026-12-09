"""Validation metrics and visualization for TSBM."""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from lightning.pytorch.loggers import TensorBoardLogger
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from torch import Tensor, nn

from dsbm_pretrain.datasets.gaussians.data_utils import GaussianBridge
from tsbm.metrics import (
    foreground_hue,
    hue_error,
    stroke_thickness,
    total_variation,
    transport_cost,
    wasserstein_1,
)
from tsbm.rewards import (
    LinearReward,
    QuadraticReward,
    ZeroReward,
)
from tsbm.sampling import sample_paths
from tsbm.visualization import (
    plot_distributions,
    plot_image_trajectories,
    plot_trajectories,
)

import matplotlib.pyplot as plt


@torch.no_grad()
def log_samples(
    trainer,
    samples: Tensor,
    decoder: nn.Module,
    tag: str,
    num_samples: int = 64,
) -> None:
    images = decoder(
        samples[:num_samples],
    ).detach().float().clamp(0, 1)

    if images.ndim == 3:
        images = images.unsqueeze(1)

    for logger in trainer.loggers:
        if isinstance(logger, TensorBoardLogger):
            logger.experiment.add_images(
                tag,
                images.cpu(),
                global_step=trainer.global_step,
                dataformats="NCHW",
            )


def log_figure(
    trainer,
    figure: Figure,
    tag: str,
    destination: Path | None = None,
) -> None:
    try:
        canvas = FigureCanvasAgg(figure)
        canvas.draw()

        image = np.asarray(
            canvas.buffer_rgba(),
        )[:, :, :3].copy()

        for logger in trainer.loggers:
            if isinstance(logger, TensorBoardLogger):
                logger.experiment.add_image(
                    tag,
                    image,
                    global_step=trainer.global_step,
                    dataformats="HWC",
                )

        if destination is not None:
            destination.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            figure.savefig(
                destination,
                dpi=figure.dpi,
                facecolor="white",
            )

    finally:
        plt.close(figure)


@torch.no_grad()
def tilted_resample(
    target: Tensor,
    reward: nn.Module,
    strength: float,
    count: int,
    seed: int,
) -> tuple[Tensor, float]:
    log_weights = (
        strength * reward(target).double()
    ).reshape(-1)

    if len(log_weights) != len(target):
        raise ValueError(
            "Expected one reward per target sample"
        )

    if not torch.isfinite(log_weights).all():
        raise FloatingPointError(
            "Nonfinite importance weights"
        )

    weights = torch.softmax(
        log_weights,
        dim=0,
    )

    ess = (
        weights.square()
        .sum()
        .reciprocal()
        .item()
    )

    generator = torch.Generator(
        device=target.device,
    ).manual_seed(seed)

    indices = torch.multinomial(
        weights,
        count,
        replacement=True,
        generator=generator,
    )

    return target[indices], ess


def tilted_bridge(
    bridge: GaussianBridge,
    reward: nn.Module,
    strength: float,
) -> GaussianBridge:
    if not math.isfinite(strength):
        raise ValueError(
            "Reward strength must be finite"
        )

    if strength == 0 or isinstance(
        reward,
        ZeroReward,
    ):
        return bridge

    if isinstance(reward, LinearReward):
        return replace(
            bridge,
            mean1=(
                bridge.mean1
                + strength
                * reward.alpha
                * bridge.variance1
            ),
        )

    if isinstance(reward, QuadraticReward):
        precision = (
            1 / bridge.variance1
            + 2 * strength * reward.alpha
        )

        if (
            not math.isfinite(precision)
            or precision <= 0
        ):
            raise ValueError(
                "Quadratic tilt is not integrable"
            )

        variance = 1 / precision

        mean = variance * (
            bridge.mean1 / bridge.variance1
            + 2
            * strength
            * reward.alpha
            * reward.target
        )

        return replace(
            bridge,
            mean1=mean,
            variance1=variance,
        )

    raise TypeError(
        "Unsupported analytical Gaussian reward"
    )


class TSBMEvaluation:
    def __init__(
        self,
        source: Tensor,
        target: Tensor,
        reward: nn.Module,
        reward_strength: float,
        sde_steps: int,
        seed: int,
        projections: int = 128,
        analytical=None,
        output_dir: str | Path | None = None,
        source_decoder: nn.Module | None = None,
        target_decoder: nn.Module | None = None,
    ) -> None:
        self.source = source.detach()
        self.reference_target = target.detach()

        self.sde_steps = sde_steps
        self.seed = seed
        self.analytical = analytical

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else None
        )

        self.source_decoder = source_decoder
        self.target_decoder = target_decoder

        for decoder in (
            source_decoder,
            target_decoder,
        ):
            if decoder is not None:
                decoder.to(
                    device=source.device,
                    dtype=source.dtype,
                )

                decoder.requires_grad_(False)
                decoder.eval()

        if isinstance(
            self.analytical,
            GaussianEvaluation,
        ):
            self.reference_target = (
                self.analytical.reference_target
                .to(source)
            )

            self.target = (
                self.analytical.target
                .to(source)
            )

        else:
            self.target, _ = tilted_resample(
                target=target,
                reward=reward,
                strength=reward_strength,
                count=len(source),
                seed=seed + 1,
            )

    def figure_path(
        self,
        name: str,
        stage: int,
    ) -> Path | None:
        if self.output_dir is None:
            return None

        return (
            self.output_dir
            / "figures"
            / name
            / f"stage_{stage + 1:04d}.png"
        )

    @torch.no_grad()
    def __call__(
        self,
        trainer,
        stage: int,
    ) -> dict[str, float]:
        model = trainer.sampling_model.eval()

        dataset = trainer.config.data.name

        generator = torch.Generator(
            device=self.source.device,
        ).manual_seed(self.seed)

        paths, times = sample_paths(
            model=model.controller.model,
            initial=self.source,
            variance=model.variance,
            steps=self.sde_steps,
            generator=generator,
        )

        generated = paths[:, -1]

        metrics = {
            "reward": trainer.reward(
                generated,
            ).mean().item(),
        }

        if self.analytical is not None:
            metrics.update(
                self.analytical(
                    model,
                    paths,
                    stage,
                )
            )

        metrics = {
            f"{dataset}_val/{name}": value
            for name, value in metrics.items()
        }

        if not all(
            math.isfinite(float(value))
            for value in metrics.values()
        ):
            raise FloatingPointError(
                "Nonfinite validation metric"
            )

        self.log_visualizations(
            trainer=trainer,
            paths=paths,
            times=times,
            dataset=dataset,
            stage=stage,
        )

        if self.output_dir is not None:
            self.save_samples(
                paths=paths,
                times=times,
                metrics=metrics,
                stage=stage,
            )

        return metrics

    @torch.no_grad()
    def log_visualizations(
        self,
        trainer,
        paths: Tensor,
        times: Tensor,
        dataset: str,
        stage: int,
    ) -> None:
        generated = paths[:, -1]
        dimension = paths.shape[-1]

        prefix = f"{dataset}_samples"

        if dimension in (1, 2):
            trajectory_figure = plot_trajectories(
                paths=paths,
                times=times,
            )

            log_figure(
                trainer=trainer,
                figure=trajectory_figure,
                tag=f"{prefix}/trajectories",
                destination=self.figure_path(
                    "trajectories",
                    stage,
                ),
            )

            gaussian_parameters = None

            if isinstance(
                self.analytical,
                GaussianEvaluation,
            ):
                gaussian_parameters = (
                    self.analytical.distribution_parameters
                )

            distribution_figure = plot_distributions(
                source=self.source,
                reference=self.reference_target,
                target=self.target,
                generated=generated,
                gaussian_parameters=gaussian_parameters,
            )

            log_figure(
                trainer=trainer,
                figure=distribution_figure,
                tag=f"{prefix}/distributions",
                destination=self.figure_path(
                    "distributions",
                    stage,
                ),
            )

        elif (
            self.source_decoder is not None
            and self.target_decoder is not None
        ):
            trajectory_figure = (
                plot_image_trajectories(
                    paths=paths,
                    times=times,
                    source_decoder=self.source_decoder,
                    target_decoder=self.target_decoder,
                )
            )

            log_figure(
                trainer=trainer,
                figure=trajectory_figure,
                tag=f"{prefix}/trajectories",
                destination=self.figure_path(
                    "trajectories",
                    stage,
                ),
            )

        if self.source_decoder is not None:
            log_samples(
                trainer=trainer,
                samples=self.source,
                decoder=self.source_decoder,
                tag=f"{prefix}/source",
            )

        if self.target_decoder is not None:
            log_samples(
                trainer=trainer,
                samples=self.reference_target,
                decoder=self.target_decoder,
                tag=f"{prefix}/reference",
            )

            log_samples(
                trainer=trainer,
                samples=self.target,
                decoder=self.target_decoder,
                tag=f"{prefix}/tilted_target",
            )

            log_samples(
                trainer=trainer,
                samples=generated,
                decoder=self.target_decoder,
                tag=f"{prefix}/generated",
            )

    @torch.no_grad()
    def save_samples(
        self,
        paths: Tensor,
        times: Tensor,
        metrics: dict,
        stage: int,
    ) -> None:
        destination = (
            self.output_dir / "samples"
        )

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        torch.save(
            {
                "source": self.source.cpu(),

                "reference_target":
                    self.reference_target.cpu(),

                "tilted_reference":
                    self.target.cpu(),

                "generated":
                    paths[:, -1].cpu(),

                "paths":
                    paths[:64].cpu(),

                "times":
                    times.cpu(),

                "metrics":
                    metrics,
            },
            destination
            / f"stage_{stage + 1:04d}.pt",
        )


class GaussianEvaluation:
    def __init__(
        self,
        bridge: GaussianBridge,
        reward: nn.Module,
        strength: float,
        num_samples: int,
        seed: int = 12345,
        time_min: float = 0.001,
        projections: int = 128,
        output_dir: str | Path | None = None,
    ) -> None:
        self.bridge = bridge

        self.tilted = tilted_bridge(
            bridge,
            reward,
            strength,
        )

        self.seed = seed

        generator = torch.Generator().manual_seed(
            seed,
        )

        noise = torch.randn(
            num_samples,
            1,
            generator=generator,
        )

        self.reference_target = (
            bridge.mean1
            + math.sqrt(bridge.variance1)
            * noise
        )

        self.target = (
            self.tilted.mean1
            + math.sqrt(self.tilted.variance1)
            * noise
        )

    @property
    def distribution_parameters(
        self,
    ) -> dict[str, tuple[float, float]]:
        return {
            "Source": (
                self.bridge.mean0,
                self.bridge.variance0,
            ),

            "Reference": (
                self.bridge.mean1,
                self.bridge.variance1,
            ),

            "Tilted target": (
                self.tilted.mean1,
                self.tilted.variance1,
            ),
        }

    @torch.no_grad()
    def __call__(
        self,
        model,
        paths: Tensor,
        stage: int,
    ) -> dict[str, float]:
        source = paths[:, 0]
        generated = paths[:, -1]

        target = self.target.to(generated)

        if len(target) != len(generated):
            generator = torch.Generator(
                device=generated.device,
            ).manual_seed(self.seed)

            target = (
                self.tilted.mean1
                + math.sqrt(
                    self.tilted.variance1,
                )
                * torch.randn(
                    generated.shape,
                    device=generated.device,
                    dtype=generated.dtype,
                    generator=generator,
                )
            )

        return {
            "tv": total_variation(
                generated,
                target,
            ),

            "w1": wasserstein_1(
                generated,
                target,
            ),

            "transport_cost": transport_cost(
                source,
                generated,
            ),
        }


class ColoredMNISTEvaluation:
    def __init__(
        self,
        source_decoder: nn.Module,
        target_decoder: nn.Module,
        target_hue: float = 0.0,
    ) -> None:
        self.source_decoder = source_decoder
        self.target_decoder = target_decoder
        self.target_hue = target_hue

    @torch.no_grad()
    def __call__(
        self,
        model,
        paths: Tensor,
        stage: int,
    ) -> dict[str, float]:
        source = paths[:, 0]
        generated = paths[:, -1]

        for decoder in (
            self.source_decoder,
            self.target_decoder,
        ):
            decoder.to(
                device=source.device,
                dtype=source.dtype,
            )

            decoder.requires_grad_(False)
            decoder.eval()

        source_images = self.source_decoder(
            source,
        ).float().clamp(0, 1)

        generated_images = self.target_decoder(
            generated,
        ).float().clamp(0, 1)

        source_width = stroke_thickness(
            source_images,
        )

        generated_width = stroke_thickness(
            generated_images,
        )

        source_hue = foreground_hue(
            source_images,
        )

        generated_hue = foreground_hue(
            generated_images,
        )

        target_hue = torch.full_like(
            generated_hue,
            self.target_hue,
        )

        valid_hue = torch.isfinite(
            generated_hue,
        )

        valid_pair = (
            valid_hue
            & torch.isfinite(source_hue)
        )

        metrics = {
            "stroke_thickness":
                generated_width.mean().item(),

            "stroke_thickness_deviation":
                (
                    generated_width - source_width
                ).abs().mean().item(),
        }

        if valid_pair.any():
            metrics["foreground_hue_error"] = (
                hue_error(
                    generated_hue[valid_pair],
                    source_hue[valid_pair],
                ).mean().item()
            )

        if valid_hue.any():
            metrics["red_hue_error"] = (
                hue_error(
                    generated_hue[valid_hue],
                    target_hue[valid_hue],
                ).mean().item()
            )

        return metrics