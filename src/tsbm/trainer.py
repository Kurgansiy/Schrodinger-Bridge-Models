"""TSBM alternating optimization trainer."""

from pathlib import Path

import lightning as L
import torch
from hydra.utils import instantiate, to_absolute_path
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from omegaconf import DictConfig, OmegaConf
from torch import Tensor, nn
from torch.utils.data import DataLoader

from dsbm_pretrain.modules.ema import create_ema, update_ema
from tsbm.dynamics import lean_adjoint, terminal_adjoint
from tsbm.modules.tsbm import TSBM
from tsbm.objectives import controller_loss, corrector_loss
from tsbm.replay_buffer import ReplayBuffer
from tsbm.sampling import sample_paths


class TSBMTrainer(L.LightningModule):
    def __init__(
        self,
        model: TSBM,
        reward: nn.Module,
        train_data,
        val_data,
        config: DictConfig,
    ) -> None:
        super().__init__()

        self.automatic_optimization = False

        self.model = model
        self.reward = reward.requires_grad_(False).eval()

        self.config = config
        self.algorithm = config.algorithm

        self.save_hyperparameters({
            "config": OmegaConf.to_container(
                config,
                resolve=True,
            ),
        })

        self.register_buffer(
            "source",
            train_data.source.detach(),
            persistent=False,
        )

        self.register_buffer(
            "val_source",
            val_data.source[:config.metrics.num_samples].detach(),
            persistent=False,
        )

        self.register_buffer(
            "val_target",
            val_data.target.detach(),
            persistent=False,
        )

        self.ema = (
            create_ema(self.model)
            if self.algorithm.ema_decay is not None
            else None
        )

        self.replay = None
        self.endpoints = None
        self.evaluation = None
        self.generator = None

    @property
    def sampling_model(self) -> TSBM:
        return self.ema if self.ema is not None else self.model

    def configure_optimizers(self):
        controller_optimizer = instantiate(
            self.config.optimizer.controller,
            params=self.model.controller.model.parameters(),
        )

        corrector_optimizer = instantiate(
            self.config.optimizer.corrector,
            params=self.model.corrector.model.parameters(),
        )

        return [
            controller_optimizer,
            corrector_optimizer,
        ]

    def train_dataloader(self):
        steps = (
            self.algorithm.controller_steps
            + self.algorithm.corrector_steps
        )

        return DataLoader(
            range(steps),
            batch_size=None,
            shuffle=False,
            num_workers=0,
        )

    def val_dataloader(self):
        return DataLoader(
            range(1),
            batch_size=None,
            num_workers=0,
        )

    def on_fit_start(self) -> None:
        self.evaluation = instantiate(
            self.config.callbacks.evaluation,
            source=self.val_source,
            target=self.val_target,
            reward=self.reward,
            reward_strength=self.algorithm.reward_strength,
            sde_steps=self.config.metrics.sde_steps,
            seed=self.config.metrics.seed,
            projections=self.config.metrics.projections,
            output_dir=to_absolute_path(self.config.output_dir),
        )

    def on_train_epoch_start(self) -> None:
        self.generator = torch.Generator(
            device=self.device,
        ).manual_seed(
            self.config.seed + self.current_epoch
        )

        self.reward.eval()

        if self.ema is not None:
            self.ema.eval()

        self.replay = None
        self.endpoints = None

    def sample_source(self, count: int) -> Tensor:
        indices = torch.randint(
            len(self.source),
            (count,),
            generator=self.generator,
            device=self.device,
        )

        return self.source[indices]

    @torch.no_grad()
    def sample_trajectories(
        self,
        count: int,
    ) -> tuple[Tensor, Tensor]:
        model = self.sampling_model
        model.eval()

        return sample_paths(
            model=model.controller.model,
            initial=self.sample_source(count),
            variance=model.variance,
            steps=self.algorithm.sde_steps,
            generator=self.generator,
        )

    def build_replay(self) -> ReplayBuffer:
        paths, times = self.sample_trajectories(
            self.algorithm.replay_size,
        )

        x1 = paths[:, -1]

        with torch.no_grad():
            residual = self.sampling_model.corrector.residual(x1)

        terminal = terminal_adjoint(
            reward=self.reward,
            x1=x1,
            corrector_residual=residual,
            reward_strength=self.algorithm.reward_strength,
        )

        adjoints = lean_adjoint(
            reference_drift=self.model.controller.reference_drift,
            paths=paths,
            times=times,
            terminal=terminal,
        )

        return ReplayBuffer(
            paths,
            adjoints,
            times,
        )

    def optimization_step(
        self,
        loss: Tensor,
        optimizer,
    ) -> None:
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite training loss")

        optimizer.zero_grad(set_to_none=True)

        self.manual_backward(loss)

        self.clip_gradients(
            optimizer,
            gradient_clip_val=self.algorithm.gradient_clip,
            gradient_clip_algorithm="norm",
        )

        optimizer.step()

    def controller_step(self, step: int) -> Tensor:
        if step % self.algorithm.replay_refresh == 0:
            self.replay = self.build_replay()

        self.model.controller.train()

        x, t, adjoint = self.replay.sample(
            self.algorithm.batch_size,
            self.generator,
        )

        return controller_loss(
            control=self.model.controller(x, t),
            adjoint=adjoint,
            sigma=self.model.sigma,
        )

    def corrector_step(self, step: int) -> Tensor:
        if step == 0:
            self.replay = None

            paths, _ = self.sample_trajectories(
                self.algorithm.corrector_size,
            )

            self.endpoints = (
                paths[:, 0].clone(),
                paths[:, -1].clone(),
            )

        self.model.corrector.train()

        x0, x1 = self.endpoints

        indices = torch.randint(
            len(x0),
            (self.algorithm.batch_size,),
            generator=self.generator,
            device=self.device,
        )

        x0 = x0[indices]
        x1 = x1[indices]

        return corrector_loss(
            prediction=self.model.corrector(x1),
            x0=x0,
            x1=x1,
            variance=self.model.variance,
        )

    def training_step(self, batch, batch_idx):
        controller_optimizer, corrector_optimizer = self.optimizers()

        if batch_idx < self.algorithm.controller_steps:
            loss = self.controller_step(batch_idx)

            self.optimization_step(
                loss,
                controller_optimizer,
            )

            if self.ema is not None:
                update_ema(
                    self.ema.controller.model,
                    self.model.controller.model,
                    self.algorithm.ema_decay,
                )

            name = "train/controller_loss"

        else:
            step = batch_idx - self.algorithm.controller_steps

            loss = self.corrector_step(step)

            self.optimization_step(
                loss,
                corrector_optimizer,
            )

            if self.ema is not None:
                update_ema(
                    self.ema.corrector.model,
                    self.model.corrector.model,
                    self.algorithm.ema_decay,
                )

            name = "train/corrector_loss"

        self.log(
            name,
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.algorithm.batch_size,
        )

    def on_train_epoch_end(self) -> None:
        self.replay = None
        self.endpoints = None

    def validation_step(self, batch, batch_idx):
        metrics = self.evaluation(
            self,
            self.current_epoch,
        )

        self.log_dict(
            metrics,
            on_step=False,
            on_epoch=True,
            batch_size=1,
        )

    def fit(self) -> None:
        output = Path(
            to_absolute_path(self.config.output_dir)
        )

        checkpoint = ModelCheckpoint(
            dirpath=output / "checkpoints",
            filename="best",
            monitor="val/f_sw2_squared",
            mode="min",
            save_top_k=1,
            save_last=True,
            save_on_train_epoch_end=False,
            enable_version_counter=False,
        )

        trainer = L.Trainer(
            max_epochs=self.algorithm.stages,
            accelerator=self.config.training.accelerator,
            devices=1,
            precision=self.config.training.precision,
            default_root_dir=output,
            num_sanity_val_steps=0,
            inference_mode=False,
            log_every_n_steps=1,
            callbacks=[checkpoint],
            logger=[
                CSVLogger(output, name="logs"),
                TensorBoardLogger(output, name="tensorboard"),
            ],
        )

        resume = self.config.training.get("resume")

        trainer.fit(
            self,
            ckpt_path=to_absolute_path(resume) if resume else None,
        )
