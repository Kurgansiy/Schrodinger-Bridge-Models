"""Validation and analytical evaluation of TSBM."""

import math
from dataclasses import replace
from pathlib import Path

import torch
from lightning.pytorch.loggers import TensorBoardLogger
from torch import Tensor, nn

from dsbm_pretrain.datasets.gaussians.data_utils import GaussianBridge
from dsbm_pretrain.metrics import (
    cross_covariance,
    drift_mse,
    gaussian_kl,
    sliced_w2_squared,
)
from dsbm_pretrain.visualization import save_image_comparison
from tsbm.rewards import LinearReward, QuadraticReward, ZeroReward
from tsbm.sampling import sample_paths


@torch.no_grad()
def log_samples(trainer, samples, decoder, tag, num_samples=64):
    images = decoder(samples[:num_samples]).clamp(0, 1)

    for logger in trainer.loggers:
        if isinstance(logger, TensorBoardLogger):
            logger.experiment.add_images(
                tag,
                images.cpu(),
                global_step=trainer.global_step,
                dataformats="NCHW",
            )

@torch.no_grad()
def tilted_resample(
    target: Tensor,
    reward: nn.Module,
    strength: float,
    count: int,
    seed: int,
) -> tuple[Tensor, float]:
    log_weights = strength * reward(target).double()

    if not torch.isfinite(log_weights).all():
        raise FloatingPointError("Nonfinite importance weights")

    weights = torch.softmax(log_weights, dim=0)
    ess = weights.square().sum().reciprocal().item()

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
        raise ValueError("Reward strength must be finite")

    if strength == 0 or isinstance(reward, ZeroReward):
        return bridge

    if isinstance(reward, LinearReward):
        return replace(
            bridge,
            mean1=(
                bridge.mean1
                + strength * reward.alpha * bridge.variance1
            ),
        )

    if isinstance(reward, QuadraticReward):
        precision = (
            1 / bridge.variance1
            + 2 * strength * reward.alpha
        )

        if not math.isfinite(precision) or precision <= 0:
            raise ValueError("Quadratic tilt is not integrable")

        variance = 1 / precision

        mean = variance * (
            bridge.mean1 / bridge.variance1
            + 2 * strength * reward.alpha * reward.target
        )

        return replace(
            bridge,
            mean1=mean,
            variance1=variance,
        )

    raise TypeError("Unsupported analytical Gaussian reward")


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

        self.sde_steps = sde_steps
        self.seed = seed
        self.projections = projections

        self.analytical = analytical

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else None
        )

        self.source_decoder = source_decoder
        self.target_decoder = target_decoder

        for decoder in (source_decoder, target_decoder):
            if decoder is not None:
                decoder.to(
                    device=source.device,
                    dtype=source.dtype,
                )
                decoder.requires_grad_(False).eval()

        self.target, self.ess = tilted_resample(
            target=target,
            reward=reward,
            strength=reward_strength,
            count=len(source),
            seed=seed + 1,
        )

        self.ess_ratio = self.ess / len(target)

    @torch.no_grad()
    def __call__(
        self,
        trainer,
        stage: int,
    ) -> dict[str, float]:
        model = trainer.sampling_model.eval()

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
        rewards = trainer.reward(generated)

        if self.source_decoder is not None:
            log_samples(
                trainer,
                self.source,
                self.source_decoder,
                "samples/source",
            )

        if self.target_decoder is not None:
            log_samples(
                trainer,
                generated,
                self.target_decoder,
                "samples/generated",
            )

        # Control energy along the sampled trajectories.
        x = paths[:, :-1].flatten(0, 1)

        t = times[:-1].repeat(
            len(paths),
        ).unsqueeze(-1)

        control = model.controller(x, t)

        energy = 0.5 * control.square().sum(dim=-1).mean()

        metrics = {
            "val/reward": rewards.mean().item(),

            "val/reward_std":
                rewards.std(unbiased=False).item(),

            "val/control_energy": energy.item(),

            "val/f_sw2_squared": sliced_w2_squared(
                generated,
                self.target,
                self.seed,
                self.projections,
            ),

            "val/target_ess": self.ess,

            "val/target_ess_ratio": self.ess_ratio,
        }

        if self.analytical is not None:
            metrics.update(
                self.analytical(model, paths, stage)
            )

        if not all(
            math.isfinite(float(value))
            for value in metrics.values()
        ):
            raise FloatingPointError(
                "Nonfinite validation metric"
            )

        if self.output_dir is not None:
            self.save_samples(
                generated,
                metrics,
                stage,
            )

        return metrics

    @torch.no_grad()
    def save_samples(
        self,
        generated: Tensor,
        metrics: dict,
        stage: int,
    ) -> None:
        destination = self.output_dir / "samples"
        destination.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "source": self.source.cpu(),
                "generated": generated.cpu(),
                "tilted_reference": self.target.cpu(),
                "metrics": metrics,
            },
            destination / f"stage_{stage + 1:04d}.pt",
        )

        if (
            self.source_decoder is not None
            and self.target_decoder is not None
        ):
            before = self.source_decoder(
                self.source[:8],
            ).cpu().numpy()

            after = self.target_decoder(
                generated[:8],
            ).cpu().numpy()[:, None]

            save_image_comparison(
                before,
                after,
                destination / f"stage_{stage + 1:04d}.png",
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
        self.reference = bridge
        self.tilted = tilted_bridge(
            bridge,
            reward,
            strength,
        )

        self.seed = seed
        self.projections = projections

        self.output_dir = (
            Path(output_dir)
            if output_dir is not None
            else None
        )

        generator = torch.Generator().manual_seed(seed)

        self.times = time_min + (
            1 - 2 * time_min
        ) * torch.rand(
            (num_samples, 1),
            generator=generator,
            dtype=torch.float64,
        )

        self.points = self.tilted.sample_marginal(
            self.times,
            generator,
        )

        self.reference_x0, self.reference_x1 = (
            self.tilted.sample_coupling(
                num_samples,
                generator,
            )
        )

    @torch.no_grad()
    def __call__(
        self,
        model,
        paths: Tensor,
        stage: int,
    ) -> dict[str, float]:
        x0 = paths[:, 0]
        generated = paths[:, -1]

        x = self.points.to(generated)
        t = self.times.to(generated)

        # Forward drift.

        predicted_drift = model(x, t)

        reference_drift = self.tilted.drift(
            x, t, "f",
        )

        old_drift = self.reference.drift(
            x, t, "f",
        )

        # Incremental controller.

        control = model.controller(x, t)

        reference_control = (
            reference_drift - old_drift
        ) / model.sigma

        # Terminal corrector.

        endpoints = self.reference_x1.to(generated)
        t1 = torch.ones_like(endpoints[:, :1])

        predicted_corrector = model.corrector(endpoints)

        reference_corrector = (
            self.tilted.drift(endpoints, t1, "b")
            / self.tilted.variance
        )

        old_corrector = (
            self.reference.drift(endpoints, t1, "b")
            / self.reference.variance
        )

        # Endpoint coupling.

        coupling = torch.cat(
            [x0, generated],
            dim=-1,
        )

        reference_coupling = torch.cat(
            [
                self.reference_x0,
                self.reference_x1,
            ],
            dim=-1,
        ).to(generated)

        covariance = cross_covariance(
            x0,
            generated,
        ).item()

        metrics = {
            "analytical_drift/f_mse": drift_mse(
                predicted_drift,
                reference_drift,
            ),

            "analytical_drift/reference_mse": drift_mse(
                model.controller.reference_drift(x, t),
                old_drift,
            ),

            "analytical_drift/controller_mse": drift_mse(
                control,
                reference_control,
            ),

            "analytical_marginal/f_kl": gaussian_kl(
                generated,
                torch.tensor(
                    [self.tilted.mean1],
                    dtype=torch.float64,
                ),
                torch.tensor(
                    [[self.tilted.variance1]],
                    dtype=torch.float64,
                ),
            ),

            "analytical_marginal/f_w2_squared": (
                sliced_w2_squared(
                    generated,
                    endpoints,
                    self.seed,
                    self.projections,
                )
            ),

            "analytical_coupling/f_kl": gaussian_kl(
                coupling,
                self.tilted.coupling_mean,
                self.tilted.coupling_covariance,
            ),

            "analytical_coupling/f_sw2_squared": (
                sliced_w2_squared(
                    coupling,
                    reference_coupling,
                    self.seed,
                    self.projections,
                )
            ),

            "analytical_coupling/f_cross_covariance":
                covariance,

            "analytical_coupling/f_cross_covariance_error":
                abs(
                    covariance
                    - self.tilted.cross_covariance
                ),

            "analytical_corrector/mse": drift_mse(
                predicted_corrector,
                reference_corrector,
            ),

            "analytical_corrector/reference_mse": drift_mse(
                model.corrector.reference(endpoints),
                old_corrector,
            ),
        }

        if self.output_dir is not None:
            destination = self.output_dir / "drift_predictions"
            destination.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "times": t.cpu(),
                    "points": x.cpu(),

                    "drift": predicted_drift.cpu(),
                    "reference_drift": reference_drift.cpu(),

                    "controller": control.cpu(),
                    "reference_controller":
                        reference_control.cpu(),

                    "corrector_points": endpoints.cpu(),
                    "corrector": predicted_corrector.cpu(),
                    "reference_corrector":
                        reference_corrector.cpu(),
                },
                destination / f"stage_{stage + 1:04d}.pt",
            )

        return metrics