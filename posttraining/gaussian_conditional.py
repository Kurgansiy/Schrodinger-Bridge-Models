"""Fixed-source diagnostics for the affine Gaussian experiment, on Apple MPS."""

import csv
from pathlib import Path

import numpy as np
import torch

from .core import rollout
from .gaussian import run

OUT = Path("outputs/swiss/gaussian_conditional")
STARTS = (-2, -1, 0, 1, 2)
METHODS = ("tsbm", "clv", "ctb")
STAGES, SAMPLES = 12, 32768


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_default_device("mps")
    rows, draws = [], {}
    for method in METHODS:

        def collect(stage, ref, control, method=method):
            if stage != STAGES:
                return
            torch.manual_seed(3091)
            w, v = control.weight.detach().cpu().flatten().tolist()
            b = control.bias.item()
            dt = 1 / ref.steps
            factor = 1 + w * dt
            for a in STARTS:
                mu, var = a, 0.0
                for i in range(ref.steps):
                    mu = factor * mu + dt * (v * i * dt + b)
                    var = factor**2 * var + dt
                starts = torch.full((SAMPLES, 1), float(a))
                y = rollout(ref, starts, control)[:, -1, 0].cpu().numpy()
                sample_mu, sample_var = y.mean(dtype=float), y.var(dtype=float, ddof=1)
                assert abs(sample_mu - mu) < 6 * (var / SAMPLES) ** 0.5
                assert abs(sample_var - var) < 6 * var * (2 / (SAMPLES - 1)) ** 0.5
                rows.append(
                    [
                        method,
                        a,
                        a + 2,
                        mu,
                        var,
                        mu - (a + 2),
                        var - 1,
                        sample_mu,
                        sample_var,
                        sample_mu - (a + 2),
                        sample_var - 1,
                    ]
                )
                draws[method, a] = y

        run(method, STAGES, 80, 1, collect)
    with (OUT / "moments.csv").open("w", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(
            [
                "method",
                "start",
                "target_mean",
                "model_mean",
                "model_variance",
                "model_mean_error",
                "model_variance_error",
                "sample_mean",
                "sample_variance",
                "sample_mean_error",
                "sample_variance_error",
            ]
        )
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 5, figsize=(14, 7), sharey=True, layout="constrained")
    for row, (method, label) in enumerate(zip(METHODS, ["TSBM", "cLV", "cTB"], strict=True)):
        for col, a in enumerate(STARTS):
            ax = axes[row, col]
            center = a + 2
            x = np.linspace(center - 4, center + 4, 201)
            ax.hist(
                draws[method, a],
                bins=64,
                range=(x[0], x[-1]),
                density=True,
                color="#62aaa7",
                label="Samples",
            )
            ax.plot(
                x,
                np.exp(-0.5 * (x - center) ** 2) / np.sqrt(2 * np.pi),
                color="#79274a",
                lw=2,
                label="Analytical density",
            )
            ax.set(xticks=[center - 2, center, center + 2], xlim=(x[0], x[-1]))
            if row == 0:
                ax.set_title(f"Start a = {a}")
            if col == 0:
                ax.set_ylabel(label + "\nDensity")
            if row == 2:
                ax.set_xlabel("Endpoint")
    axes[0, -1].legend(fontsize=8)
    fig.suptitle("Conditional endpoint distributions · 32,768 paths per panel")
    fig.savefig(OUT / "densities.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
