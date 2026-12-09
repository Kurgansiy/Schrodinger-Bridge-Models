"""Run all three actual Hydra/Lightning entrypoints on committed Swiss Roll assets.

Small CPU runs exercise both phases, evaluation, checkpoint serialization and
D2E epoch-boundary resume. They test execution, not training convergence.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def run(command, destination):
    destination.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "MPLCONFIGDIR": str(destination / "matplotlib"),
        "HYDRA_FULL_ERROR": "1",
    }
    result = subprocess.run(
        [sys.executable, *command], cwd=ROOT, env=env, capture_output=True, text=True
    )
    (destination / "smoke.log").write_text(result.stdout + result.stderr)
    if result.returncode:
        raise RuntimeError(
            f"Smoke failed; see {destination / 'smoke.log'}\n{result.stderr[-4000:]}"
        )


def inspect(destination, method):
    checkpoint = torch.load(
        destination / "checkpoints/last.ckpt", weights_only=True, map_location="cpu"
    )
    if checkpoint["epoch"] != 1:
        raise AssertionError("Expected two completed alternating epochs")
    for key, value in checkpoint["state_dict"].items():
        if not torch.isfinite(value).all():
            raise AssertionError(f"Nonfinite checkpoint tensor: {key}")
    samples = torch.load(
        destination / "samples/stage_0002.pt", weights_only=True, map_location="cpu"
    )
    assert torch.isfinite(samples["generated"]).all()
    assert all(math.isfinite(v) for v in samples["metrics"].values())
    rows = list(csv.DictReader((destination / "logs/version_0/metrics.csv").open()))
    required = (
        ["train/controller_loss", "train/corrector_loss"]
        if method == "tsbm"
        else [f"train/{method}_loss", "train/backward_mle"]
    )
    losses = {}
    for key in required:
        values = [float(row[key]) for row in rows if row.get(key)]
        assert len(values) == 2 and all(math.isfinite(v) for v in values), (key, values)
        losses[key] = values
    return {
        "losses": losses,
        "metrics": samples["metrics"],
        "checkpoint": str(destination / "checkpoints/last.ckpt"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/integration_smoke" / datetime.now().strftime("%Y%m%d_%H%M%S_%f"),
    )
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory to preserve previous runs: {output}")
    results = {}
    for method in ("tsbm", "clv", "ctb"):
        destination = output / method
        common = [
            "algorithm.stages=2",
            "algorithm.batch_size=4",
            "algorithm.sde_steps=8",
            "algorithm.replay_size=8",
            "algorithm.replay_refresh=1",
            "algorithm.ema_decay=null",
            "metrics.num_samples=32",
            "metrics.sde_steps=8",
            "metrics.projections=8",
            "training.accelerator=cpu",
            f"output_dir={destination}",
        ]
        if method == "tsbm":
            command = [
                "scripts/train_tsbm.py",
                "--config-name",
                "tsbm/swiss_roll",
                *common,
                "algorithm.controller_steps=2",
                "algorithm.corrector_steps=2",
                "algorithm.corrector_size=16",
            ]
        else:
            command = [
                "scripts/train_d2e_tsbm.py",
                "--config-name",
                "d2e_tsbm/swiss_roll",
                *common,
                f"algorithm.method={method}",
                f"algorithm.group_size={4 if method == 'clv' else 1}",
                "algorithm.forward_steps=2",
                "algorithm.backward_steps=2",
                "algorithm.backward_size=16",
            ]
        run(command, destination)
        results[method] = inspect(destination, method)
        if method != "tsbm":
            resumed = output / f"{method}_resumed"
            resume_command = [
                arg for arg in command if not arg.startswith(("algorithm.stages=", "output_dir="))
            ]
            resume_command += [
                "algorithm.stages=3",
                f"output_dir={resumed}",
                f"training.resume={destination / 'checkpoints/last.ckpt'}",
            ]
            run(resume_command, resumed)
            state = torch.load(
                resumed / "checkpoints/last.ckpt", weights_only=True, map_location="cpu"
            )
            assert state["epoch"] == 2
            assert state["global_step"] > 0
            results[method]["resume"] = "passed (completed stage 3)"
        print(f"{method}: passed", flush=True)
        (output / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"Report: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
