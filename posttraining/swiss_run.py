"""Run one paired Swiss Roll experiment and track its artifacts in local MLflow."""

import argparse
import csv
import fcntl
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from urllib.parse import unquote, urlparse
from zipfile import ZipFile

import numpy as np
import torch

from .swiss_evaluation import (
    REWARDS,
    Evaluator,
    load_cycle8,
    projection_directions,
    reward_values,
    sample_endpoints,
    sample_reference,
)
from .swiss_training import SwissTrainer, TrainConfig, preserve_rng

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("pref", "naive_am", "naive_clv", "naive_ctb", "tsbm", "draft_k", "d2e_clv", "d2e_ctb")
MILESTONES = (6, 12, 24)
EXPERIMENT = "Swiss Roll paired post-training"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def key_for(config):
    encoded = json.dumps(config, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_file(path, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def write_json(path, data):
    with atomic_file(path, "w") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_arrays(path, **arrays):
    with atomic_file(path, "wb") as stream:
        np.savez_compressed(stream, **arrays)


def device():
    if not torch.backends.mps.is_available():
        raise RuntimeError("The paired Swiss Roll protocol requires an available Apple MPS device.")
    return torch.device("mps")


def protocol(args):
    if args.strength < 0 or not math.isfinite(args.strength):
        raise ValueError("strength must be finite and nonnegative")
    if min(args.cycles, args.eval_steps, args.eval_batch_size, args.bank_size) <= 0:
        raise ValueError(
            "cycles, evaluation steps, batch size and reference bank size must be positive"
        )
    if args.time_budget is not None and (
        not math.isfinite(args.time_budget) or args.time_budget <= 0
    ):
        raise ValueError("time budget must be positive and finite")
    if args.eval_seed == args.bank_seed:
        raise ValueError("The reference bank and paired evaluation require separate noise seeds.")
    cfg = TrainConfig(
        method=args.method,
        seed=args.seed,
        lam=args.strength,
        steps=args.steps,
        loss_steps=args.loss_steps,
        forward_updates=args.forward_updates,
        backward_updates=args.backward_updates,
        refresh_every=args.refresh_every,
        replay_groups=args.replay_groups,
        batch_groups=args.batch_groups,
        group_size=args.group_size,
        replay_mix=args.replay_mix,
        draft_k=args.draft_k,
        backward_paths=args.backward_paths,
        backward_batch=args.backward_batch,
        corrector_paths=args.corrector_paths,
        corrector_updates=args.corrector_updates,
        corrector_batch=args.corrector_batch,
    )
    module_dir = Path(__file__).parent
    code = {
        name: digest(module_dir / name)
        for name in (
            "swiss_run.py",
            "swiss_training.py",
            "swiss_evaluation.py",
            "swiss.py",
            "core.py",
        )
    }
    runtime = {name: version(name) for name in ("torch", "numpy", "scipy", "mlflow")}
    runtime.update(python=platform.python_version(), os=platform.platform(), device="mps")
    archive_hash = digest(args.archive)
    with ZipFile(args.archive) as zipped:
        member = "dsbm_brownian_baseline/results/swiss/cycle_8.pt"
        with zipped.open(member) as stream:
            pretrain_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    revision = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    evaluation = dict(
        steps=args.eval_steps,
        seed=args.eval_seed,
        batch_size=args.eval_batch_size,
        bank_size=args.bank_size,
        bank_seed=args.bank_seed,
        repeats=4,
    )
    ref_identity = dict(
        schema=2,
        evaluation=evaluation,
        archive=archive_hash,
        runtime=runtime,
        code={k: code[k] for k in ("swiss_evaluation.py", "swiss.py")},
    )
    config = dict(
        method=args.method,
        objective=args.objective,
        strength=args.strength,
        seed=args.seed,
        cycles=args.cycles if args.time_budget is None else None,
        time_budget=args.time_budget,
        train=asdict(cfg),
        evaluation=evaluation,
        runtime=runtime,
        source_sha256=code,
        archive_sha256=archive_hash,
        pretraining_cycle=8,
        pretraining_sha256=pretrain_hash,
        git_revision=revision,
        matched_grid=args.matched_grid,
        beta=1.0,
        variant=args.variant,
    )
    return cfg, config, key_for(ref_identity)


def shared_reference(root, ref_key, config, data):
    directory = root / "evaluation" / ref_key
    file = directory / "reference.npz"
    ev = config["evaluation"]
    with lock(directory / ".lock"):
        if not file.exists():
            starts = data.starts.repeat_interleave(ev["repeats"], 0)
            torch.mps.synchronize()
            begin = time.perf_counter()
            legacy, energy = sample_endpoints(
                data.forward,
                None,
                starts,
                steps=ev["steps"],
                seed=ev["seed"],
                batch_size=ev["batch_size"],
            )
            torch.mps.synchronize()
            inference_seconds = time.perf_counter() - begin
            bank = sample_reference(
                data,
                size=ev["bank_size"],
                seed=ev["bank_seed"],
                steps=ev["steps"],
                batch_size=ev["batch_size"],
            )
            write_arrays(
                file,
                schema=2,
                legacy_inference_seconds=inference_seconds,
                starts=data.starts.cpu().numpy(),
                source_id=np.repeat(np.arange(len(data.starts)), ev["repeats"]),
                legacy=legacy,
                legacy_energy=energy,
                bank=bank,
                real_target=data.real_target,
                directions=projection_directions(),
            )
    with np.load(file) as arrays:
        reference = dict(arrays)
    base_file = directory / "baseline.npz"
    with lock(directory / ".lock"):
        if not base_file.exists():
            ids = reference["source_id"]
            write_arrays(
                base_file,
                source_id=ids,
                start=reference["starts"][ids],
                endpoint=reference["legacy"],
                control_energy=reference["legacy_energy"],
            )
    reference["base_file"] = str(base_file)
    return file, reference


def evaluator_for(config, reference):
    strength = config["strength"]
    temperature = 1 / strength if strength else math.inf
    return Evaluator(
        reference["bank"],
        reference["legacy"],
        reference["real_target"],
        config["objective"],
        temperature,
        directions=reference["directions"],
        repeats=config["evaluation"]["repeats"],
    )


def shared_target(ref, config, evaluator):
    file = ref.parent / "targets" / f"{config['objective']}-{config['strength']}.npz"
    with lock(ref.parent / ".lock"):
        if not file.exists():
            maps = evaluator.mass_maps(evaluator.legacy)
            write_arrays(
                file,
                weights=evaluator.weights,
                legacy_weights=evaluator.legacy_weights,
                real_weights=evaluator.real_weights,
                **{
                    k: v
                    for k, v in maps.items()
                    if k
                    in (
                        "edges",
                        "target",
                        "legacy_target",
                        "real",
                        "real_tilted",
                        "pretrained",
                        "cell_edges",
                        "cell_target",
                    )
                },
                **evaluator.target_summary,
            )
    return file


def open_tracking(root, key, config):
    from mlflow import MlflowClient
    from mlflow.entities import Param

    uri = f"sqlite:///{root / 'mlflow.db'}"
    with lock(root / ".locks" / "mlflow"):
        client = MlflowClient(tracking_uri=uri)
        exp = client.get_experiment_by_name(EXPERIMENT)
        exp_id = (
            exp.experiment_id
            if exp
            else client.create_experiment(
                EXPERIMENT, artifact_location=(root / "artifacts").as_uri()
            )
        )
        matches = client.search_runs([exp_id], filter_string=f"tags.swiss_key = '{key}'")
        if len(matches) > 1:
            raise RuntimeError(f"Multiple MLflow records claim the same run key {key}")
        tracked = (
            matches[0]
            if matches
            else client.create_run(exp_id, run_name=key, tags={"swiss_key": key})
        )
        tracked_id = tracked.info.run_id
        params = dict(
            method=config["method"],
            objective=config["objective"],
            seed=config["seed"],
            strength=config["strength"],
            beta=1,
            config_hash=key_for(config),
            pretraining_cycle=8,
            variant=config["variant"],
            archive_sha256=config["archive_sha256"],
            cycles=config["cycles"],
            time_budget=config["time_budget"],
            git_revision=config["git_revision"],
            pretraining_sha256=config["pretraining_sha256"],
            matched_grid=config["matched_grid"],
        )
        params.update({f"eval.{k}": v for k, v in config["evaluation"].items()})
        # Preserve both training and evaluation settings when they use the same name.
        params.update({f"train.{k}": v for k, v in config["train"].items()})
        client.log_batch(tracked_id, params=[Param(k, str(v)) for k, v in params.items()])

        artifact_uri = urlparse(tracked.info.artifact_uri)
        if artifact_uri.scheme != "file":
            raise ValueError(f"Expected local MLflow artifact storage, got {artifact_uri.scheme}")
        directory = Path(unquote(artifact_uri.path))
        directory.mkdir(parents=True, exist_ok=True)
        alias = root / "runs" / key
        alias.parent.mkdir(exist_ok=True)
        if not alias.exists():
            alias.symlink_to(os.path.relpath(directory, alias.parent), target_is_directory=True)
        if alias.resolve() != directory.resolve():
            raise ValueError(f"The run alias {alias} points at another MLflow run")
    return client, tracked, directory


def commit_row(directory, row, client, run_id, timestamp):
    from mlflow.entities import Metric

    file = directory / "metrics.csv"
    records = []
    if file.exists():
        with file.open(newline="") as stream:
            records = [r for r in csv.DictReader(stream) if int(r["cycle"]) < row["cycle"]]
    if records and int(records[-1]["cycle"]) != row["cycle"] - 1:
        raise RuntimeError("Checkpoint and cycle metrics disagree")
    fields = dict.fromkeys([*(records[0] if records else []), *row])
    with atomic_file(file, "w") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
        writer.writerow(row)
    client.log_batch(
        run_id,
        metrics=[
            Metric(name, float(value), timestamp, row["cycle"]) for name, value in row.items()
        ],
    )


def save_progress(directory, payload, milestone):
    latest = directory / "latest.pt"
    with atomic_file(latest, "wb") as stream:
        torch.save(payload, stream)
    if milestone:
        link_checkpoint(directory, payload["row"]["cycle"])


def link_checkpoint(directory, cycle):
    target = directory / "checkpoints" / f"{cycle:02d}.pt"
    target.parent.mkdir(exist_ok=True)
    if not target.exists():
        os.link(directory / "latest.pt", target)
    return target


def sample_policy(data, trainer, config, steps=None):
    ev = config["evaluation"]
    starts = data.starts.repeat_interleave(ev["repeats"], 0)
    with preserve_rng(data.source.device):
        return sample_endpoints(
            data.forward,
            trainer.control,
            starts,
            steps=steps or ev["steps"],
            seed=ev["seed"],
            batch_size=ev["batch_size"],
        )


def artifact_path(directory, cycle):
    return directory / "endpoints" / f"{cycle:02d}.npz"


def matched_steps(config):
    return config["train"]["loss_steps"] or config["train"]["steps"]


def score_cycle(directory, data, trainer, config, evaluator, reference, timing):
    cycle = timing["cycle"]
    ids = reference["source_id"]
    starts = reference["starts"][ids]
    score = {}
    grids = [("", config["evaluation"]["steps"])]
    if config["matched_grid"]:
        grids.append(("matched_", matched_steps(config)))
    for prefix, steps in grids:
        if not prefix and cycle == 0:
            endpoints, energy = reference["legacy"], reference["legacy_energy"]
            inference_seconds = float(reference["legacy_inference_seconds"])
        else:
            torch.mps.synchronize()
            begin = time.perf_counter()
            endpoints, energy = sample_policy(data, trainer, config, steps=steps)
            torch.mps.synchronize()
            inference_seconds = time.perf_counter() - begin
        metric_start = time.perf_counter()
        metrics = evaluator.score(starts, endpoints, energy)
        maps = evaluator.mass_maps(endpoints)
        metrics.update(
            inference_seconds=inference_seconds, metric_seconds=time.perf_counter() - metric_start
        )
        score.update({prefix + k: v for k, v in metrics.items()})
        suffix = "_matched" if prefix else ""
        if not prefix and cycle == 0:
            # A single immutable baseline artifact is shared by all methods and seeds.
            file = Path(reference["base_file"])
            name = artifact_path(directory, cycle)
            name.parent.mkdir(exist_ok=True)
            if not name.exists():
                os.link(file, name)
        else:
            write_arrays(
                directory / f"endpoints{suffix}" / f"{cycle:02d}.npz",
                source_id=ids,
                start=starts,
                endpoint=endpoints,
                control_energy=energy,
            )
        write_arrays(
            directory / f"maps{suffix}" / f"{cycle:02d}.npz",
            **{
                k: v
                for k, v in maps.items()
                if k in ("edges", "generated", "residual", "cell_generated", "cell_residual")
            },
        )
    return {**timing, **score}


def validate_checkpoint(checkpoint):
    checkpoint = checkpoint.resolve()
    directory = checkpoint.parent.parent
    meta = json.loads((directory / "run.json").read_text())
    payload = torch.load(checkpoint, weights_only=True, map_location="cpu")
    config = meta["config"]
    if payload["config_hash"] != key_for(config):
        raise ValueError("Checkpoint and run configuration hashes differ")
    archive = Path(meta["archive"])
    if digest(archive) != config["archive_sha256"]:
        raise ValueError("The cycle-8 archive has changed")
    data = load_cycle8(archive, device())
    objective = config["objective"]
    trainer = SwissTrainer(
        TrainConfig(**config["train"]),
        data.forward,
        data.backward,
        data.source,
        lambda points: reward_values(points, objective),
        resume=payload["trainer"],
    )
    cycle = payload["row"]["cycle"]
    if int(trainer.cycle) != cycle or int(checkpoint.stem) != cycle:
        raise ValueError("Checkpoint cycle differs from logged cycle")
    endpoints, energy = sample_policy(data, trainer, config)
    with np.load(artifact_path(directory, cycle)) as cloud:
        np.testing.assert_allclose(endpoints, cloud["endpoint"], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(energy, cloud["control_energy"], rtol=1e-5, atol=1e-5)
        ids = np.repeat(np.arange(len(data.starts)), config["evaluation"]["repeats"])
        np.testing.assert_array_equal(cloud["source_id"], ids)
        np.testing.assert_array_equal(cloud["start"], data.starts.cpu().numpy()[ids])
        err = float(np.max(np.abs(endpoints - cloud["endpoint"])))
    with np.load(meta["ref_file"]) as reference:
        evaluator = evaluator_for(config, reference)
        score = evaluator.score(data.starts.cpu().numpy()[ids], endpoints, energy)
        if config["matched_grid"]:
            ends, eng = sample_policy(data, trainer, config, steps=matched_steps(config))
            with np.load(directory / "endpoints_matched" / f"{cycle:02d}.npz") as cloud:
                np.testing.assert_allclose(ends, cloud["endpoint"], rtol=1e-5, atol=1e-5)
                np.testing.assert_allclose(eng, cloud["control_energy"], rtol=1e-5, atol=1e-5)
            score.update(
                {
                    "matched_" + k: v
                    for k, v in evaluator.score(data.starts.cpu().numpy()[ids], ends, eng).items()
                }
            )
    with (directory / "metrics.csv").open(newline="") as stream:
        row = next(r for r in csv.DictReader(stream) if int(r["cycle"]) == cycle)
    for name, value in score.items():
        np.testing.assert_allclose(value, float(row[name]), rtol=1e-5, atol=1e-5, err_msg=name)
    write_json(
        directory / "validation" / f"{cycle:02d}.json",
        dict(
            cycle=cycle,
            checkpoint_sha256=digest(checkpoint),
            count=len(endpoints),
            max_endpoint_abs_error=err,
            metric_count=len(score),
            pid=os.getpid(),
            status="passed",
        ),
    )
    print(f"Validated {checkpoint.name} on {len(endpoints)} paired endpoints", flush=True)


def ensure_validation(directory, cycle, enabled):
    if not enabled:
        return
    checkpoint = directory / "checkpoints" / f"{cycle:02d}.pt"
    expected_hash = digest(checkpoint)
    receipt = directory / "validation" / f"{cycle:02d}.json"

    def verified():
        try:
            record = json.loads(receipt.read_text())
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            return False
        return (
            isinstance(record, dict)
            and record.get("status") == "passed"
            and record.get("cycle") == cycle
            and record.get("checkpoint_sha256") == expected_hash
        )

    if not verified():
        subprocess.run(
            [
                sys.executable,
                "-m",
                "posttraining.swiss_run",
                "--validate-checkpoint",
                str(checkpoint),
            ],
            check=True,
            cwd=ROOT,
        )
        if not verified():
            raise RuntimeError(f"No valid verification receipt for {checkpoint}")


def done(config, cycle, train_seconds):
    if config["method"] == "pref":
        return True
    if config["time_budget"] is not None:
        return train_seconds >= config["time_budget"]
    return cycle >= config["cycles"]


def run(args):
    dev = device()
    root = args.output.resolve()
    cfg, config, ref_key = protocol(args)
    key = f"{args.objective}-{args.method}-l{args.strength:g}-s{args.seed}-{key_for(config)}"
    validate = args.checkpoint_validation == "all" or (
        args.checkpoint_validation == "seed1" and args.seed == 1
    )
    with lock(root / ".locks" / key):
        client, tracked, directory = open_tracking(root, key, config)
        run_id = tracked.info.run_id
        meta_file = directory / "run.json"
        if meta_file.is_file():
            meta = json.loads(meta_file.read_text())
            if meta["config"] != config:
                raise RuntimeError(
                    "The stored run configuration differs from the requested configuration"
                )
            if meta["status"] == "finished":
                if validate:
                    final = meta["final_cycle"]
                    for cycle in sorted({final, *(c for c in MILESTONES if c <= final)}):
                        ensure_validation(directory, cycle, True)
                client.set_terminated(run_id, status="FINISHED")
                print(f"Already finished {key}", flush=True)
                return directory
        meta = dict(
            config=config,
            status="running",
            run_id=run_id,
            run_key=key,
            archive=str(args.archive.resolve()),
            tracking_uri=f"sqlite:///{root / 'mlflow.db'}",
        )
        client.update_run(run_id, status="RUNNING")
        try:
            data = load_cycle8(args.archive, dev)
            ref, reference = shared_reference(root, ref_key, config, data)
            evaluator = evaluator_for(config, reference)
            target = shared_target(ref, config, evaluator)
            for shared, name in ((ref, "reference.npz"), (target, "target.npz")):
                exposed = directory / name
                if not exposed.exists():
                    os.link(shared, exposed)
            meta.update(ref_file=str(ref), target_file=str(target))
            write_json(meta_file, meta)
            latest = directory / "latest.pt"
            payload = (
                torch.load(latest, weights_only=True, map_location="cpu")
                if latest.exists()
                else None
            )
            if payload and payload["config_hash"] != key_for(config):
                raise ValueError(
                    "Interrupted run's checkpoint differs from requested configuration"
                )
            trainer = SwissTrainer(
                cfg,
                data.forward,
                data.backward,
                data.source,
                lambda points: reward_values(points, args.objective),
                resume=payload["trainer"] if payload else None,
            )
            baseline = payload is None
            while True:
                if payload is None:
                    if baseline:
                        timing = dict(
                            cycle=0,
                            init_seconds=0.0,
                            forward_seconds=0.0,
                            backward_seconds=0.0,
                            cycle_seconds=0.0,
                            train_seconds=0.0,
                            forward_updates=0,
                            backward_updates=0,
                            init_updates=0,
                            total_updates=0,
                            forward_paths=0,
                            backward_paths=0,
                            init_paths=0,
                        )
                        baseline = False
                    else:
                        timing = trainer.run_cycle()
                    cycle = int(timing["cycle"])
                    row = score_cycle(
                        directory, data, trainer, config, evaluator, reference, timing
                    )
                    if not all(math.isfinite(float(value)) for value in row.values()):
                        raise FloatingPointError(f"Nonfinite metric at cycle {cycle}")
                    finished = done(config, cycle, timing["train_seconds"])
                    payload = dict(
                        trainer=trainer.state_dict(),
                        config_hash=key_for(config),
                        row={
                            k: (v.item() if isinstance(v, np.generic) else v)
                            for k, v in row.items()
                        },
                        timestamp=int(time.time() * 1000),
                    )
                    save_progress(directory, payload, cycle in MILESTONES or finished)
                row = payload["row"]
                cycle = int(row["cycle"])
                finished = done(config, cycle, row["train_seconds"])
                commit_row(directory, row, client, run_id, payload["timestamp"])
                if cycle in MILESTONES or finished:
                    link_checkpoint(directory, cycle)
                    ensure_validation(directory, cycle, validate)
                print(f"{key} cycle={cycle} train_seconds={row['train_seconds']:.2f}", flush=True)
                if finished:
                    break
                payload = None
            meta.update(status="finished", final_cycle=cycle, train_seconds=row["train_seconds"])
            write_json(meta_file, meta)
            client.set_terminated(run_id, status="FINISHED")
        except BaseException as error:
            meta.update(status="failed", error=f"{type(error).__name__}: {error}")
            write_json(meta_file, meta)
            client.set_terminated(run_id, status="FAILED")
            raise
    return directory


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--validate-checkpoint", type=Path)
    p.add_argument("--method", choices=METHODS, default="pref")
    p.add_argument("--objective", choices=REWARDS, default="right_shift")
    p.add_argument("--strength", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/swiss30")
    p.add_argument("--archive", type=Path, default=ROOT / "DSBM_Brownian_SwissRoll_ColorMNIST.zip")
    p.add_argument(
        "--variant", default="standard", help="Study arm recorded in the run configuration"
    )
    p.add_argument("--matched-grid", action="store_true", help="Also evaluate on the loss grid")
    p.add_argument("--checkpoint-validation", choices=("all", "none", "seed1"), default="seed1")
    p.add_argument("--cycles", type=int, default=24)
    p.add_argument(
        "--time-budget",
        type=float,
        help="Stop after the first full cycle reaching this many training seconds",
    )
    for option, default in {
        "steps": 64,
        "loss-steps": None,
        "forward-updates": 80,
        "backward-updates": 100,
        "refresh-every": 40,
        "replay-groups": 512,
        "batch-groups": 32,
        "group-size": 4,
        "draft-k": 8,
        "backward-paths": 2048,
        "backward-batch": 64,
        "corrector-paths": 4096,
        "corrector-updates": 300,
        "corrector-batch": 128,
        "eval-steps": 256,
        "eval-seed": 3091,
        "eval-batch-size": 512,
        "bank-size": 16384,
        "bank-seed": 73991,
    }.items():
        p.add_argument("--" + option, type=int, default=default)
    p.add_argument("--replay-mix", type=float, default=0.0)
    return p


def main():
    args = parser().parse_args()
    if args.validate_checkpoint:
        validate_checkpoint(args.validate_checkpoint)
    else:
        run(args)


if __name__ == "__main__":
    main()
