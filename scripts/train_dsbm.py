"""Construct and train a DSBM experiment from one flat Hydra configuration."""

import logging
from functools import partial
from pathlib import Path

import hydra
import lightning as L
import torch
from hydra.utils import instantiate, to_absolute_path
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
from omegaconf import DictConfig, OmegaConf

from dsbm_pretrain.metrics import sliced_w2_squared
from dsbm_pretrain.modules.factory import build_drift
from dsbm_pretrain.objectives import regression_loss
from dsbm_pretrain.sampling.sampling import export_weights, sample_sde
from dsbm_pretrain.trainer import DSBMConfig, DSBMTrainer

logger = logging.getLogger(__name__)


def validate_resume_config(
    checkpoint_path: str,
    config: dict,
) -> None:
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )
    previous_config = checkpoint["dsbm"]["config"]

    for key in ("seed", "data", "model", "algorithm", "optimizer", "metrics"):
        if previous_config[key] != config[key]:
            raise ValueError(f"Resume configuration differs in {key}")


def build_dsbm_module(
    config: dict,
    source: torch.Tensor,
    target: torch.Tensor,
) -> DSBMTrainer:
    algorithm = dict(config["algorithm"])

    variance = algorithm.pop("variance")
    time_min = algorithm.pop("time_min")

    dsbm_config = DSBMConfig(
        seed=config["seed"],
        **algorithm,
    )

    models = {
        direction: build_drift(**config["model"])
        for direction in ("f", "b")
    }

    objective = partial(
        regression_loss,
        variance=variance,
        time_min=time_min,
    )

    sampler = partial(sample_sde, variance=variance)

    metric = partial(
        sliced_w2_squared,
        **config["metrics"],
    )

    optimizer_factory = partial(
        torch.optim.Adam,
        lr=config["optimizer"]["learning_rate"],
    )

    return DSBMTrainer(
        models=models,
        source=source,
        target=target,
        objective=objective,
        sampler=sampler,
        metric=metric,
        optimizer_factory=optimizer_factory,
        config=dsbm_config,
        checkpoint_metadata=config,
    )


def build_lightning_trainer(
    config: dict,
    output_dir: Path,
) -> tuple[L.Trainer, ModelCheckpoint]:
    training = config["training"]

    checkpoint = ModelCheckpoint(
        dirpath=output_dir / "checkpoints",
        filename="best",
        monitor="val/f_sw2_squared",
        mode="min",
        save_top_k=1,
        save_last=True,
        enable_version_counter=False,
    )

    callbacks = [
        instantiate(callback_config)
        for callback_config in config.get("callbacks", {}).values()
    ]
    callbacks.append(checkpoint)

    loggers = [
        CSVLogger(output_dir, name="logs"),
        TensorBoardLogger(
            output_dir,
            name="tensorboard",
            default_hp_metric=False,
        ),
    ]

    for experiment_logger in loggers:
        experiment_logger.log_hyperparams(config)

    trainer = L.Trainer(
        accelerator=training["accelerator"],
        devices=training["devices"],
        precision=training["precision"],
        max_epochs=training["cycles"],
        deterministic=True,
        num_sanity_val_steps=0,
        enable_progress_bar=training["progress_bar"],
        logger=loggers,
        log_every_n_steps=training["log_every_n_steps"],
        callbacks=callbacks,
        default_root_dir=output_dir,
    )

    return trainer, checkpoint


@hydra.main(version_base="1.3", config_path="../configs", config_name="dsbm/swiss_roll")
def main(cfg: DictConfig) -> None:
    torch.set_num_threads(cfg.threads)
    L.seed_everything(cfg.seed, workers=True)

    config = OmegaConf.to_container(cfg, resolve=True)

    resume = (
        to_absolute_path(cfg.training.resume)
        if cfg.training.resume
        else None
    )

    if resume:
        validate_resume_config(resume, config)

    output_dir = Path(to_absolute_path(cfg.output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, output_dir / "config.yaml", resolve=True)

    train_data = instantiate(cfg.data.train)
    valid_data = instantiate(cfg.data.validation)
    valid_loader = instantiate(cfg.data.dataloader, dataset=valid_data)

    module = build_dsbm_module(
        config=config,
        source=train_data.source,
        target=train_data.target,
    )

    trainer, checkpoint = build_lightning_trainer(
        config=config,
        output_dir=output_dir,
    )

    trainer.fit(
        module,
        val_dataloaders=valid_loader,
        ckpt_path=resume,
    )

    if not checkpoint.best_model_path:
        raise RuntimeError("Training finished without a best checkpoint")

    export_weights(
        checkpoint.best_model_path,
        output_dir / "selected.pt",
    )

    logger.info("Best checkpoint: %s", checkpoint.best_model_path)
    logger.info("Inference weights: %s", output_dir / "selected.pt")


if __name__ == "__main__":
    main()