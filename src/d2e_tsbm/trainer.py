"""Alternating cLV/cTB and fresh-forward backward MLE using master's trainer."""

import math

import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from d2e_tsbm.objectives import backward_mle, clv_loss, ctb_loss, discrepancy
from tsbm.sampling import sample_paths
from tsbm.trainer import TSBMTrainer


class D2ETSBMTrainer(TSBMTrainer):
    """Reuse source sampling, clipping, evaluation, logging and checkpoint lifecycle.

    Cached forward groups become off-policy after an optimizer update. The
    backward phase always discards those groups and samples the updated forward
    model; its parameters stay fixed throughout that phase.
    """

    def __init__(self, model, reward, train_data, val_data, config):
        a = config.algorithm
        if not math.isfinite(a.beta) or a.beta <= 0:
            raise ValueError("beta must be positive and finite")
        if a.ema_decay is not None:
            raise ValueError("D2E uses the current controller for backward MLE; set ema_decay=null")
        if a.behavior not in ("current", "reference"):
            raise ValueError("behavior must be current or reference")
        for key in (
            "stages",
            "forward_steps",
            "backward_steps",
            "batch_size",
            "replay_size",
            "replay_refresh",
            "backward_size",
            "sde_steps",
            "group_size",
        ):
            if int(a[key]) != a[key] or a[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if model.method == "clv" and a.group_size < 2:
            raise ValueError("cLV requires at least two independent paths per source")
        # Shared evaluation uses lambda = 1/beta; training uses beta directly.
        a.reward_strength = 1.0 / a.beta
        super().__init__(model, reward, train_data, val_data, config)
        self.forward_paths = self.backward_paths = self.path_times = None

    def configure_optimizers(self):
        parameters = list(self.model.controller.model.residual.parameters())
        if self.model.partition is not None:
            parameters += list(self.model.partition.parameters())
        return [
            instantiate(self.config.optimizer.controller, params=parameters),
            instantiate(
                self.config.optimizer.backward,
                params=self.model.reversal.model.residual.parameters(),
            ),
        ]

    def train_dataloader(self):
        return DataLoader(
            range(self.algorithm.forward_steps + self.algorithm.backward_steps),
            batch_size=None,
            num_workers=0,
        )

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        self.forward_paths = self.backward_paths = self.path_times = None

    @torch.no_grad()
    def build_forward_paths(self):
        a = self.algorithm
        initial = self.sample_source(a.replay_size).repeat_interleave(a.group_size, dim=0)
        controller = self.model.controller.eval()
        net = controller.model if a.behavior == "current" else controller.model.reference
        paths, self.path_times = sample_paths(
            net,
            initial,
            self.model.variance,
            a.sde_steps,
            self.generator,
        )
        # Whole groups are sampled together; paths within each group share x0.
        self.forward_paths = paths.reshape(a.replay_size, a.group_size, *paths.shape[1:])

    def forward_step(self, step):
        a = self.algorithm
        if self.forward_paths is None or step % a.replay_refresh == 0:
            self.build_forward_paths()
        self.model.controller.train()
        ids = torch.randint(
            a.replay_size, (a.batch_size,), device=self.device, generator=self.generator
        )
        paths = self.forward_paths[ids].flatten(0, 1)
        delta = discrepancy(self.model, paths, self.path_times, self.reward, a.beta)
        if self.model.method == "clv":
            return clv_loss(delta.reshape(a.batch_size, a.group_size))
        return ctb_loss(delta, self.model.log_partition(paths[:, 0]))

    def backward_step(self, step):
        a = self.algorithm
        if step == 0:
            self.forward_paths = None
            # Fresh source draws and current forward parameters, never replay/EMA/reference.
            self.backward_paths, self.path_times = self.sample_trajectories(a.backward_size)
        self.model.reversal.train()
        ids = torch.randint(
            len(self.backward_paths), (a.batch_size,), device=self.device, generator=self.generator
        )
        return backward_mle(self.model, self.backward_paths[ids], self.path_times)

    def training_step(self, batch, batch_idx):
        forward_optimizer, backward_optimizer = self.optimizers()
        if batch_idx < self.algorithm.forward_steps:
            loss = self.forward_step(batch_idx)
            optimizer, name = forward_optimizer, f"train/{self.model.method}_loss"
        else:
            loss = self.backward_step(batch_idx - self.algorithm.forward_steps)
            optimizer, name = backward_optimizer, "train/backward_mle"
        self.optimization_step(loss, optimizer)
        self.log(
            name,
            loss.detach(),
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=self.algorithm.batch_size,
        )
        return loss.detach()

    def on_train_epoch_end(self):
        super().on_train_epoch_end()
        self.forward_paths = self.backward_paths = self.path_times = None

    def on_save_checkpoint(self, checkpoint):
        checkpoint["d2e_tsbm"] = {
            "format_version": 1,
            "method": self.model.method,
            "time_convention": "original_time_scaled_dsbm",
            "variance": self.model.variance.detach().cpu(),
        }

    def on_load_checkpoint(self, checkpoint):
        metadata = checkpoint.get("d2e_tsbm", {})
        if metadata.get("format_version") != 1 or metadata.get("method") != self.model.method:
            raise ValueError("Expected a matching D2E Lightning checkpoint for resume")
        previous = checkpoint["hyper_parameters"]["config"]
        for key in ("seed", "data", "model", "optimizer", "reward"):
            if previous[key] != self.hparams["config"][key]:
                raise ValueError(f"Resume configuration differs: {key}")
        for key in (
            "method",
            "beta",
            "variance",
            "sde_steps",
            "group_size",
            "behavior",
            "forward_steps",
            "backward_steps",
            "replay_refresh",
            "batch_size",
            "replay_size",
            "backward_size",
            "gradient_clip",
        ):
            if previous["algorithm"][key] != self.config.algorithm[key]:
                raise ValueError(f"Resume configuration differs: algorithm.{key}")
