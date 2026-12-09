"""TSBM post-training entrypoint."""

import hydra
import lightning as L
from hydra.utils import instantiate, to_absolute_path
from omegaconf import DictConfig

from tsbm.modules.tsbm import TSBM
from tsbm.trainer import TSBMTrainer


@hydra.main(
    version_base="1.3",
    config_path="../configs",
    config_name="tsbm/gaussians",
)
def main(cfg: DictConfig) -> None:
    L.seed_everything(cfg.seed, workers=True)

    train_data = instantiate(cfg.data.train)
    val_data = instantiate(cfg.data.validation)

    model = TSBM.from_pretrained(
        checkpoint=to_absolute_path(cfg.reference.checkpoint),
        variance=cfg.algorithm.variance,
        **cfg.model,
    )

    reward = instantiate(cfg.reward)

    trainer = TSBMTrainer(
        model=model,
        reward=reward,
        train_data=train_data,
        val_data=val_data,
        config=cfg,
    )

    trainer.fit()


if __name__ == "__main__":
    main()