"""Compare the frozen DSBM reference and post-trained TSBM from one checkpoint.

Run from the repository root; relative data/decoder paths are resolved there.
Both models receive identical queries and Brownian increments.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from matplotlib.figure import Figure
from omegaconf import OmegaConf

from dsbm_pretrain.datasets.colored_mnist.data_utils import decode_latents
from dsbm_pretrain.modules.drift import DriftNet
from dsbm_pretrain.sampling.sampling import sample_sde


def load_models(checkpoint: Path, use_ema: bool = True):
    """Load raw network predictions, so sample_sde applies drift scaling once.

    Only the current Lightning TSBM checkpoint format is supported. The frozen
    reference is embedded in the checkpoint; no external pretrained file is needed.
    """
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = OmegaConf.create(saved["hyper_parameters"]["config"])
    state = saved["state_dict"]
    prefix = "ema" if use_ema and any(k.startswith("ema.") for k in state) else "model"
    models = []
    for name in ("reference", "model"):
        key_prefix = f"{prefix}.controller.{name}."
        weights = {
            k.removeprefix(key_prefix): v for k, v in state.items() if k.startswith(key_prefix)
        }
        model = DriftNet(**config.model)
        # Preserve float64 checkpoints as well as the usual float32 weights.
        model.to(dtype=weights["layers.0.weight"].dtype)
        model.load_state_dict(weights, strict=True)
        models.append(model.eval())
    variance = state[f"{prefix}.controller.variance"]
    return models[0], models[1], variance, config, prefix


def save_comparison(results: dict, destination: Path) -> None:
    """Show decoded source/before/after images, or endpoint distributions."""
    if "source_rgb" in results:
        count = min(len(results["source_rgb"]), 8)
        draws = min(results["before_rgb"].shape[1], 4)
        figure = Figure(figsize=(2 * (1 + 2 * draws), 2 * count), layout="constrained")
        axes = figure.subplots(count, 1 + 2 * draws, squeeze=False)
        titles = ["Source"] + [f"Before: {i + 1}" for i in range(draws)]
        titles += [f"After: {i + 1}" for i in range(draws)]
        for row in range(count):
            images = [
                results["source_rgb"][row],
                *results["before_rgb"][row, :draws],
                *results["after_rgb"][row, :draws],
            ]
            for column, image in enumerate(images):
                axis = axes[row, column]
                axis.imshow(np.clip(image.transpose(1, 2, 0), 0, 1))
                axis.set_axis_off()
                if row == 0:
                    axis.set_title(titles[column])
    elif results["source"].shape[-1] in (1, 2):
        figure = Figure(figsize=(6, 5), layout="constrained")
        axis = figure.subplots()
        for key in ("source", "before", "after"):
            points = results[key].reshape(-1, results["source"].shape[-1])
            if points.shape[1] == 1:
                axis.hist(points[:, 0], bins=30, density=True, alpha=0.5, label=key)
            else:
                axis.scatter(*points.T, alpha=0.5, s=12, label=key)
        axis.legend()
    else:
        return
    figure.savefig(destination, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="TSBM .ckpt file")
    parser.add_argument("--input", type=Path, help="Source .npy or .npz with a source key")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/tsbm_samples"))
    parser.add_argument("--queries", type=int, default=8)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--steps", type=int, help="Default: checkpoint metrics.sde_steps")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--no-ema", action="store_true", help="Use online weights instead of EMA")
    parser.add_argument("--no-decode", action="store_true", help="Save only latent samples")
    parser.add_argument("--save-trajectories", action="store_true")
    args = parser.parse_args()
    if min(args.queries, args.draws, args.threads) < 1:
        parser.error("queries, draws and threads must be positive")
    if args.steps is not None and args.steps < 1:
        parser.error("steps must be positive")
    torch.set_num_threads(args.threads)
    before, after, variance, config, weights = load_models(args.checkpoint, not args.no_ema)
    steps = args.steps if args.steps is not None else config.metrics.sde_steps
    if args.input is None:
        source = instantiate(config.data.validation).source[: args.queries]
    elif args.input.suffix == ".npz":
        with np.load(args.input) as data:
            source = torch.as_tensor(data["source"][: args.queries])
    else:
        source = torch.as_tensor(np.load(args.input)[: args.queries])
    if source.ndim != 2 or source.shape[1] != config.model.dimension or len(source) == 0:
        raise ValueError(f"Expected nonempty source of shape (N, {config.model.dimension})")
    if not torch.isfinite(source).all():
        raise ValueError("Source must be finite")
    source = source.to(device=args.device, dtype=next(before.parameters()).dtype)
    initial = source.repeat_interleave(args.draws, dim=0)
    results = {"source": source.cpu().numpy()}
    for name, model in (("before", before), ("after", after)):
        sampled = sample_sde(
            model.to(args.device),
            initial,
            variance.to(args.device),
            steps=steps,
            seed=args.seed,
            return_path=args.save_trajectories,
            preserve_dtype=True,
        )
        if args.save_trajectories:
            sampled, paths = sampled
            results[f"{name}_trajectories"] = (
                paths.cpu()
                .numpy()
                .reshape(
                    len(source),
                    args.draws,
                    steps + 1,
                    -1,
                )
            )
        results[name] = sampled.cpu().numpy().reshape(len(source), args.draws, -1)
    if config.data.get("color_assets") and not args.no_decode:
        assets = config.data.color_assets
        results["source_rgb"] = decode_latents(results["source"], assets, domain=0)
        for name in ("before", "after"):
            results[f"{name}_rgb"] = decode_latents(results[name], assets, domain=1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_dir / "samples.npz", **results)
    save_comparison(results, args.output_dir / "comparison.png")
    OmegaConf.save(
        OmegaConf.create(
            {
                "checkpoint": str(args.checkpoint.resolve()),
                "weights": weights,
                "input": str(args.input.resolve()) if args.input else "data.validation.source",
                "queries": len(source),
                "draws": args.draws,
                "steps": steps,
                "seed": args.seed,
                "device": args.device,
                "save_trajectories": args.save_trajectories,
                "decode_rgb": "source_rgb" in results,
                "training_config": OmegaConf.to_container(config, resolve=True),
            }
        ),
        args.output_dir / "config.yaml",
    )
    print(f"Saved comparison samples to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
