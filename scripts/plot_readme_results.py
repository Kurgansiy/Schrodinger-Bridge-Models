"""Reproduce README figures from saved experiments; never retrain models."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from dsbm_pretrain.datasets.colored_mnist.decoder import LatentDecoder
from tsbm.modules.tsbm import TSBM
from tsbm.rewards import StrokeThicknessReward
from tsbm.sampling import sample_paths


def read_metrics(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    return {
        key: (
            np.array([int(row["epoch"]) + 1 for row in rows if row[key]]),
            np.array([float(row[key]) for row in rows if row[key]]),
        )
        for key in rows[0]
        if key not in ("epoch", "step")
    }


def finish(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def gaussian_figures(run: Path, baselines: Path, output: Path) -> None:
    metrics = read_metrics(run / "logs/version_0/metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, direction in zip(axes, ("f", "b"), strict=True):
        ax.semilogy(*metrics[f"analytical_drift/{direction}_mse"])
        ax.set(
            title=f"{'Forward' if direction == 'f' else 'Backward'} drift",
            xlabel="DSBM cycle",
            ylabel="Drift MSE vs analytical",
        )
        ax.grid(alpha=0.25)
    finish(fig, output / "dsbm_drift_convergence.png")

    baseline_logs = {
        name: EventAccumulator(str(baselines / name)).Reload()
        for name in ("analytical_exact", "analytical_numerical")
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for ax, direction in zip(axes, ("f", "b"), strict=True):
        tag = f"analytical_coupling/{direction}_sw2_squared"
        ax.semilogy(*metrics[tag], label="DSBM")
        for (name, log), style, color in zip(
            baseline_logs.items(), ("--", ":"), ("tab:orange", "tab:green"), strict=True
        ):
            ax.axhline(
                log.Scalars(tag)[0].value,
                linestyle=style,
                color=color,
                label=name.replace("_", " "),
            )
        ax.set(
            title=f"{'Forward' if direction == 'f' else 'Backward'} coupling",
            xlabel="DSBM cycle",
            ylabel="Coupling SW2 squared",
        )
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    finish(fig, output / "dsbm_coupling_convergence.png")


def tsbm_curves(run: Path, output: Path) -> None:
    metrics = read_metrics(run / "logs/version_0/metrics.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, tag, title in zip(
        axes.flat,
        ("train/controller_loss", "train/corrector_loss", "val/reward", "val/f_sw2_squared"),
        (
            "Controller loss",
            "Corrector loss",
            "Mean terminal reward (higher is better)",
            "SW2 squared vs tilted validation target",
        ),
        strict=True,
    ):
        ax.plot(*metrics[tag])
        if tag.startswith("train/"):
            ax.set_yscale("log")
        ax.set(title=title, xlabel="TSBM stage")
        ax.grid(alpha=0.25)
    finish(fig, output / "tsbm_training.png")


@torch.no_grad()
def sampling_figure(run: Path, output: Path) -> None:
    checkpoint = torch.load(run / "checkpoints/last.ckpt", map_location="cpu", weights_only=True)
    config = checkpoint["hyper_parameters"]["config"]
    reward_config = config["reward"]["reward"]
    if (
        not reward_config["_target_"].endswith(".StrokeThicknessReward")
        or reward_config["target_width"] != 7.0
    ):
        raise ValueError("The sampling comparison requires a thick_stroke run (target_width=7)")
    model = TSBM.from_pretrained(
        config["reference"]["checkpoint"], config["algorithm"]["variance"], **config["model"]
    )
    model.eval()
    # The local last.ckpt is from stage 1; final validation samples exist separately.
    # Use the last saved stage, without selecting examples or stages by reward.
    samples_path = max(
        (run / "samples").glob("stage_*.pt"),
        key=lambda path: int(path.stem.removeprefix("stage_")),
    )
    stage = int(samples_path.stem.removeprefix("stage_"))
    saved = torch.load(samples_path, weights_only=True)
    source = saved["source"]
    paths, _ = sample_paths(
        model.controller.reference,
        source,
        model.variance,
        config["metrics"]["sde_steps"],
        torch.Generator().manual_seed(config["metrics"]["seed"]),
    )
    samples = [paths[:, -1], saved["generated"]]
    assets = config["data"]["color_assets"]
    source_decoder = LatentDecoder(assets, domain=0)
    target_decoder = LatentDecoder(assets, domain=1)
    images = [source_decoder(source), *(target_decoder(x) for x in samples)]
    width_metric = StrokeThicknessReward(target_width=7.0)
    widths = [width_metric.stroke_width(2 * image - 1) for image in images[1:]]
    rewards = [width_metric(2 * image - 1) for image in images[1:]]
    np.testing.assert_allclose(rewards[1].mean().item(), saved["metrics"]["val/reward"], rtol=1e-5)
    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for row, (batch, label) in enumerate(
        zip(images, ("Source (3)", "DSBM: no reward", f"TSBM: stage {stage}"), strict=True)
    ):
        for col in range(8):
            axes[row, col].imshow(
                batch[col].permute(1, 2, 0).numpy().clip(0, 1), interpolation="nearest"
            )
            axes[row, col].set(xticks=[], yticks=[])
            if row:
                axes[row, col].set_xlabel(f"w={widths[row - 1][col]:.2f}", fontsize=9)
        axes[row, 0].set_ylabel(label, fontsize=10)
    finish(fig, output / "tsbm_thick_stroke_samples.png")
    summary = {
        "run": str(run),
        "reference_checkpoint": config["reference"]["checkpoint"],
        "tsbm_samples": str(samples_path),
        "config_checkpoint_epoch": checkpoint["epoch"],
        "stage": stage,
        "sampling_seed": config["metrics"]["seed"],
        "samples": len(source),
        "sde_steps": config["metrics"]["sde_steps"],
        "reward_strength": config["algorithm"]["reward_strength"],
        "dsbm": {"mean_width": widths[0].mean().item(), "mean_reward": rewards[0].mean().item()},
        "tsbm": {"mean_width": widths[1].mean().item(), "mean_reward": rewards[1].mean().item()},
    }
    (output / "sampling_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dsbm-run",
        type=Path,
        default=Path("outputs/gaussians/seed_42/2026-12-07_18-09-59-543492"),
    )
    parser.add_argument(
        "--baselines",
        type=Path,
        default=Path("outputs/gaussians/seed_42/2026-12-07_18-09-50-004934/baselines"),
    )
    parser.add_argument(
        "--tsbm-run",
        type=Path,
        default=Path("outputs/tsbm/colored_mnist/seed_42/2026-12-07_21-20-51-634038"),
    )
    parser.add_argument("--output", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    gaussian_figures(args.dsbm_run, args.baselines, args.output)
    tsbm_curves(args.tsbm_run, args.output)
    sampling_figure(args.tsbm_run, args.output)


if __name__ == "__main__":
    main()
