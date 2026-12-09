"""Additional evaluation callbacks for DSBM experiments."""

from pathlib import Path

import lightning as L
import torch
from hydra.utils import to_absolute_path

from dsbm_pretrain.datasets.gaussians.data_utils import GaussianBridge
from dsbm_pretrain.dynamics import scaled_drift
from dsbm_pretrain.metrics import (
    cross_covariance,
    drift_mse,
    gaussian_kl,
    sliced_w2_squared,
)
from dsbm_pretrain.trainer import DSBMTrainer


class GaussianEvaluation(L.Callback):
    """Evaluate learned bridges against the analytical Gaussian solution."""

    def __init__(
        self,
        bridge: GaussianBridge,
        num_samples: int,
        time_min: float,
        seed: int,
        output_dir: str,
        projections: int = 128,
    ) -> None:
        super().__init__()

        if num_samples < 3:
            raise ValueError("At least three evaluation samples required")

        if not 0 < time_min < 0.5:
            raise ValueError("time_min must be in (0, 0.5)")

        self.bridge = bridge
        self.seed = seed
        self.projections = projections
        self.output_dir = Path(to_absolute_path(output_dir))

        generator = torch.Generator().manual_seed(seed)

        self.times = time_min + (1 - 2 * time_min) * torch.rand(
            (num_samples, 1),
            generator=generator,
        )

        self.points = bridge.sample_marginal(
            self.times,
            generator,
        )

        self.reference_x0, self.reference_x1 = bridge.sample_coupling(
            num_samples,
            generator,
        )

        self.reference_coupling = torch.cat(
            [self.reference_x0, self.reference_x1],
            dim=-1,
        )

    @torch.no_grad()
    def on_validation_epoch_end(
        self,
        trainer: L.Trainer,
        pl_module: DSBMTrainer,
    ) -> None:
        if trainer.sanity_checking:
            return

        bridge = self.bridge
        device = pl_module.device
        dtype = next(pl_module.ema.parameters()).dtype

        t = self.times.to(device=device, dtype=dtype)
        xt = self.points.to(device=device, dtype=dtype)

        x0 = self.reference_x0.to(device=device, dtype=dtype)
        x1 = self.reference_x1.to(device=device, dtype=dtype)

        metrics = {}
        predictions = {}

        for direction in ("f", "b"):
            model = pl_module.ema[direction]

            # Drift evaluation

            predicted_drift = scaled_drift(
                model(xt, t),
                t,
                bridge.variance,
                direction,
            )

            reference_drift = bridge.drift(
                xt,
                t,
                direction,
            )

            metrics[f"analytical_drift/{direction}_mse"] = drift_mse(
                predicted_drift,
                reference_drift,
            )

            predictions[direction] = {
                "predicted": predicted_drift.cpu(),
                "reference": reference_drift.cpu(),
            }

            # Generate endpoint samples

            if direction == "f":
                initial = x0
                reference = x1
                mean = bridge.mean1
                variance = bridge.variance1
            else:
                initial = x1
                reference = x0
                mean = bridge.mean0
                variance = bridge.variance0

            generated = pl_module.sampler(
                model,
                initial,
                direction=direction,
                steps=pl_module.config.validation_sde_steps,
                seed=self.seed,
            )

            # Marginal distribution metrics

            metrics[f"analytical_marginal/{direction}_kl"] = gaussian_kl(
                generated,
                reference_mean=torch.tensor(
                    [mean],
                    dtype=torch.float64,
                ),
                reference_covariance=torch.tensor(
                    [[variance]],
                    dtype=torch.float64,
                ),
            )

            metrics[f"analytical_marginal/{direction}_w2_squared"] = (
                sliced_w2_squared(
                    generated,
                    reference,
                    seed=self.seed,
                    projections=self.projections,
                )
            )

            # Coupling metrics

            if direction == "f":
                generated_x0, generated_x1 = initial, generated
            else:
                generated_x0, generated_x1 = generated, initial

            generated_coupling = torch.cat(
                [generated_x0, generated_x1],
                dim=-1,
            )

            metrics[f"analytical_coupling/{direction}_kl"] = gaussian_kl(
                generated_coupling,
                bridge.coupling_mean,
                bridge.coupling_covariance,
            )

            metrics[f"analytical_coupling/{direction}_sw2_squared"] = (
                sliced_w2_squared(
                    generated_coupling,
                    self.reference_coupling,
                    seed=self.seed,
                    projections=self.projections,
                )
            )

            covariance = cross_covariance(
                generated_x0,
                generated_x1,
            ).item()

            metrics[
                f"analytical_coupling/{direction}_cross_covariance"
            ] = covariance

            metrics[
                f"analytical_coupling/{direction}_cross_covariance_error"
            ] = abs(covariance - bridge.cross_covariance)

        pl_module.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            logger=True,
            prog_bar=False,
        )

        # Store predictions for multi-run bias-variance analysis.

        if trainer.is_global_zero:
            prediction_dir = self.output_dir / "drift_predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)

            torch.save(
                {
                    "epoch": trainer.current_epoch,
                    "times": self.times,
                    "points": self.points,
                    "predictions": predictions,
                },
                prediction_dir / f"epoch_{trainer.current_epoch:04d}.pt",
            )