"""Hydra entrypoint for conditional D2E-TSBM fine-tuning."""

import hydra
import lightning as L
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from d2e_tsbm.checkpoints import load_legacy_residuals
from d2e_tsbm.model import D2ETSBM
from d2e_tsbm.trainer import D2ETSBMTrainer


@hydra.main(version_base="1.3", config_path="../configs", config_name="d2e_tsbm/swiss_roll")
def main(cfg: DictConfig):
    L.seed_everything(cfg.seed, workers=True)
    if not cfg.reference.checkpoint:
        raise ValueError("Set reference.checkpoint to an existing pretrained DSBM checkpoint")
    model = D2ETSBM.from_pretrained(
        to_absolute_path(cfg.reference.checkpoint),
        cfg.algorithm.variance,
        method=cfg.algorithm.method,
        **cfg.model,
    )
    if cfg.training.warm_start:
        if cfg.training.resume:
            raise ValueError("Use either warm_start (legacy weights) or resume (Lightning state)")
        load_legacy_residuals(
            model,
            to_absolute_path(cfg.training.warm_start),
            reference_checkpoint=to_absolute_path(cfg.reference.checkpoint),
        )
    trainer = D2ETSBMTrainer(
        model,
        instantiate(cfg.reward),
        instantiate(cfg.data.train),
        instantiate(cfg.data.validation),
        cfg,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
