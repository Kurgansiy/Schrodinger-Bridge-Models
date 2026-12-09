"""Audit the Swiss seed-1 reproduction against saved observations and MLflow."""

import csv
import hashlib
import io
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from mlflow import MlflowClient

HERE = Path(__file__).resolve().parent
ARCHIVE_RESULTS = HERE / "results"
LEGACY = {"tsbm": "TSBM", "d2e_clv": "cLV", "d2e_ctb": "cTB"}


def fingerprint() -> str:
    paths = [
        "swiss.py",
        "core.py",
        "swiss_training.py",
        "swiss_evaluation.py",
        "swiss_run.py",
        "swiss_gate.py",
        "swiss_sweep.py",
    ]
    digest = hashlib.sha256()
    for path in [
        *(HERE / name for name in paths),
        HERE.parent / "uv.lock",
        HERE.parent / "DSBM_Brownian_SwissRoll_ColorMNIST.zip",
    ]:
        digest.update(path.read_bytes())
    digest.update(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE))
    for value in (
        platform.platform(),
        platform.python_version(),
        *(version(name) for name in ("torch", "numpy", "scipy", "mlflow")),
    ):
        digest.update(value.encode())
    return digest.hexdigest()


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(root: Path, directories: dict[str, Path]) -> dict:
    client = MlflowClient(tracking_uri=f"sqlite:///{root.resolve() / 'mlflow.db'}")
    archived = ARCHIVE_RESULTS / "swiss_clouds24"
    counts = {
        (r["method"], int(r["cycle"])): int(r["right"])
        for r in read_rows(ARCHIVE_RESULTS / "swiss_cycle8_100/runs.csv")
        if r["seed"] == "1"
    }
    distances = {
        (r["method"], int(r["cycle"])): r
        for r in read_rows(ARCHIVE_RESULTS / "swiss_geometry100/distances.csv")
        if r["seed"] == "1"
    }
    result = {}
    for method, original in LEGACY.items():
        path = directories[method]
        meta = json.loads((path / "run.json").read_text())
        require(meta["status"].lower() == "finished", f"Unfinished run {path}")
        run_id = meta["run_id"]
        run = client.get_run(run_id)
        require(run.info.status == "FINISHED", f"MLflow status {run.info.status}")
        rows = {int(r["cycle"]): r for r in read_rows(path / "metrics.csv")}
        require(set(rows) == set(range(25)), f"{method}: missing cycle metrics")
        for key in (
            "train_seconds",
            "hit_rate",
            "sliced_w1",
            "sliced_w2_squared",
            "mean_reward",
            "transport_cost",
            "control_energy",
            "endpoint_to_target",
            "target_to_endpoint",
        ):
            history = {int(m.step): m.value for m in client.get_metric_history(run_id, key)}
            require(set(history) == set(rows), f"{method}: MLflow missing {key}")
            np.testing.assert_allclose(
                [history[i] for i in rows], [float(r[key]) for r in rows.values()]
            )
        times = np.array([float(rows[i]["train_seconds"]) for i in range(25)])
        require(np.isfinite(times).all() and (np.diff(times) > 0).all(), f"Invalid times {method}")
        for cycle in range(1, 25):
            require(
                int(float(rows[cycle]["hit_count"])) == counts[original, cycle],
                f"{method}: right-side count differs from archive at cycle {cycle}",
            )
        for cycle in (6, 12, 24):
            for key in ("endpoint_to_target", "target_to_endpoint"):
                np.testing.assert_allclose(
                    float(rows[cycle][key]),
                    float(distances[original, cycle][key]),
                    rtol=1e-5,
                    atol=1e-6,
                )
            checkpoint = path / "checkpoints" / f"{cycle:02}.pt"
            require(checkpoint.is_file(), "Missing checkpoint")
            proof = json.loads((path / "validation" / f"{cycle:02}.json").read_text())
            require(
                proof["count"] == 4096
                and proof["status"] == "passed"
                and proof["checkpoint_sha256"]
                == hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                f"Missing validation for {method} at cycle {cycle}",
            )
        for cycle, file in [(0, "baseline.npy"), (24, f"{original}_1_24.npy")]:
            with np.load(path / "endpoints" / f"{cycle:02}.npz") as npz:
                actual = npz["endpoint"]
                np.testing.assert_allclose(actual, np.load(archived / file), rtol=1e-5, atol=1e-5)
        with ZipFile(archived / "swiss_cycle24_seed1.zip") as archive:
            oracle = torch.load(
                io.BytesIO(archive.read(original + ".pt")), weights_only=True, map_location="cpu"
            )["modules"]
        restored = torch.load(path / "checkpoints/24.pt", weights_only=True, map_location="cpu")[
            "trainer"
        ]["modules"]
        require(set(restored) == set(oracle), f"Archived modules differ for {original}")
        for module, weights in oracle.items():
            require(set(restored[module]) == set(weights), f"Parameters differ for {module}")
            for name, value in weights.items():
                torch.testing.assert_close(restored[module][name], value, atol=0, rtol=0)
        result[method] = dict(
            run_id=run_id,
            right_at_24=counts[original, 24],
            train_seconds=times[-1],
            folder=str(path.resolve()),
        )
    return dict(source_hash=fingerprint(), device="mps", seed=1, runs=result)
