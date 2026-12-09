"""Save source/translation pairs without modifying sampled states."""

from pathlib import Path

import lightning as L
import matplotlib.pyplot as plt
import torch


class PixelSamples(L.Callback):
    def __init__(self, output_dir, count=8):
        self.output_dir = Path(output_dir)
        self.count = count

    @torch.no_grad()
    def on_validation_batch_end(self, trainer, module, outputs, batch, batch_idx, dataloader_idx=0):
        if not trainer.is_global_zero or batch_idx != 0:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for direction, states in zip(("f", "b"), batch, strict=True):
            source = states[: self.count]
            generated = module.sampler(
                module.ema[direction],
                source,
                direction=direction,
                steps=module.config.validation_sde_steps,
                seed=12345,
            )
            fig, axes = plt.subplots(2, len(source), squeeze=False, figsize=(len(source), 2))
            for row, images in enumerate((source, generated)):
                for col, image in enumerate(images):
                    axes[row, col].imshow(image.reshape(28, 28).cpu(), cmap="gray", vmin=-1, vmax=1)
                    axes[row, col].axis("off")
            fig.savefig(self.output_dir / f"{direction}_stage_{trainer.current_epoch + 1:04d}.png")
            plt.close(fig)
