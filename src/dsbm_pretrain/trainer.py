"""Lightning orchestration of alternating DSBM Markovian projections."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import lightning as L
import torch
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from dsbm_pretrain.datasets.coupling import build_coupling_dataloader
from dsbm_pretrain.modules.ema import create_ema, update_ema
from dsbm_pretrain.randomness import ExperimentRNG
from dsbm_pretrain.sampling.coupling import (
    EmpiricalCoupling,
    sample_coupling,
    sample_marginal,
)


@dataclass(frozen=True)
class DSBMConfig:
    steps_per_projection: int
    batch_size: int
    coupling_size: int
    coupling_sde_steps: int
    validation_sde_steps: int
    ema_decay: float
    gradient_clip: float
    seed: int

    def __post_init__(self) -> None:
        counts = {
            "steps_per_projection": self.steps_per_projection,
            "batch_size": self.batch_size,
            "coupling_size": self.coupling_size,
            "coupling_sde_steps": self.coupling_sde_steps,
            "validation_sde_steps": self.validation_sde_steps,
        }

        for name, value in counts.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")

        if not 0 <= self.ema_decay < 1:
            raise ValueError("EMA decay must be in [0, 1)")

        if not self.gradient_clip > 0:
            raise ValueError("Gradient clipping threshold must be positive")


class DSBMTrainer(L.LightningModule):
    """One epoch consists of backward and forward Markovian projections."""

    def __init__(
        self,
        models: dict[str, nn.Module],
        source: Tensor,
        target: Tensor,
        *,
        objective: Callable[..., Tensor],
        sampler: Callable[..., Tensor],
        metric: Callable[[Tensor, Tensor], float],
        optimizer_factory: Callable[[Iterable[nn.Parameter]], Optimizer],
        config: DSBMConfig,
        checkpoint_metadata: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()

        if set(models) != {"f", "b"} or models["f"] is models["b"]:
            raise ValueError("Provide independent forward and backward models")

        self.automatic_optimization = False
        self.config = config

        self.models = nn.ModuleDict(models)
        self.ema = create_ema(self.models)

        self.objective = objective
        self.sampler = sampler
        self.metric = metric
        self.optimizer_factory = optimizer_factory

        self.register_buffer("source", source, persistent=False)
        self.register_buffer("target", target, persistent=False)

        self.coupling = EmpiricalCoupling()

        self.checkpoint_metadata = checkpoint_metadata or {}
        self._restored_state: dict[str, Any] | None = None

    def configure_optimizers(self) -> list[Optimizer]:
        return [
            self.optimizer_factory(self.models[direction].parameters())
            for direction in ("b", "f")
        ]

    def train_dataloader(self) -> DataLoader:
        return build_coupling_dataloader(
            coupling=self.coupling,
            batch_size=self.config.batch_size,
            num_batches=2 * self.config.steps_per_projection,
            generator=self.rng.pair_generator,
            seed=self.config.seed,
        )

    def on_fit_start(self) -> None:
        if self.trainer.world_size != 1:
            raise ValueError(
                "DSBM coupling currently requires single-device training"
            )

        self.rng = ExperimentRNG(
            seed=self.config.seed,
            device=self.device,
        )

        if self._restored_state is None:
            self.coupling.update(
                sample_marginal(
                    self.source,
                    self.config.coupling_size,
                    self.rng.pair_generator,
                ),
                sample_marginal(
                    self.target,
                    self.config.coupling_size,
                    self.rng.pair_generator,
                ),
            )
        else:
            state = self._restored_state

            self.coupling.update(
                state["cache0"].to(self.device),
                state["cache1"].to(self.device),
            )

            self.rng.load_state_dict(state)
            self._restored_state = None

    def on_train_epoch_start(self) -> None:
        self.ema.eval()

    def training_step(
        self,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,
    ) -> Tensor:
        x0, x1 = batch

        direction = (
            "b" if batch_idx < self.config.steps_per_projection else "f"
        )

        backward_optimizer, forward_optimizer = self.optimizers()
        optimizer = (
            backward_optimizer if direction == "b" else forward_optimizer
        )

        model = self.models[direction]
        self.toggle_optimizer(optimizer)

        loss = self.objective(
            model,
            x0,
            x1,
            direction,
            self.rng.objective_generator,
        )

        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite DSBM loss")

        optimizer.zero_grad(set_to_none=True)
        self.manual_backward(loss)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            self.config.gradient_clip,
            error_if_nonfinite=True,
        )

        optimizer.step()
        self.untoggle_optimizer(optimizer)

        update_ema(
            self.ema[direction],
            model,
            self.config.ema_decay,
        )

        self.log(
            f"train/{direction}_loss",
            loss.detach(),
            on_step=False,
            on_epoch=True,
            batch_size=self.config.batch_size,
        )

        if (batch_idx + 1) % self.config.steps_per_projection == 0:
            marginal = self.source if direction == "f" else self.target

            x0, x1 = sample_coupling(
                model=self.ema[direction],
                marginal=marginal,
                sampler=self.sampler,
                direction=direction,
                num_samples=self.config.coupling_size,
                steps=self.config.coupling_sde_steps,
                generator=self.rng.pair_generator,
                seed=self.rng.coupling_seed(
                    self.current_epoch,
                    direction,
                ),
            )

            self.coupling.update(x0, x1)

        return loss.detach()

    def validation_step(
        self,
        batch: tuple[Tensor, Tensor],
        batch_idx: int,
    ) -> None:
        source, target = batch

        for direction in ("f", "b"):
            initial, reference = (
                (source, target)
                if direction == "f"
                else (target, source)
            )

            predicted = self.sampler(
                self.ema[direction],
                initial,
                direction=direction,
                steps=self.config.validation_sde_steps,
                seed=self.rng.validation_seed,
            )

            distance = self.metric(predicted, reference)

            if not torch.isfinite(torch.as_tensor(distance)):
                raise FloatingPointError(
                    f"Nonfinite validation distance: {direction}"
                )

            self.log(
                f"val/{direction}_sw2_squared",
                distance,
                on_step=False,
                on_epoch=True,
                prog_bar=True,
                batch_size=len(initial),
            )

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["dsbm"] = {
            "cache0": self.coupling.x0,
            "cache1": self.coupling.x1,
            "config": self.checkpoint_metadata,
            **self.rng.state_dict(),
        }

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        self._restored_state = checkpoint["dsbm"]
