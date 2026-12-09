"""Reproduce the published seed, then launch paired Swiss Roll experiments serially on MPS."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .swiss_gate import LEGACY, fingerprint, verify

METHODS = (*LEGACY, "naive_am", "naive_clv", "naive_ctb", "draft_k")
STRENGTHS = {
    "right_shift": (1, 0.5, 2, 0),
    "inner_endpoint": (1, 2, 4),
    "outer_endpoint": (1, 2, 4),
    "grid_lines": (1, 2, 4),
}
ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def params(method, seed=1, objective="right_shift", strength=1, **options):
    if options:
        varying = "_".join(f"{key}-{value}" for key, value in options.items())
        options["variant"] = varying
    return dict(method=method, seed=seed, objective=objective, strength=strength, **options)


def jobs(seeds, ablations, seconds):
    for objective, strengths in STRENGTHS.items():
        for strength in strengths:
            yield params("pref", objective=objective, strength=strength)
            for seed in range(1, seeds + 1):
                for method in METHODS:
                    yield params(method, seed, objective, strength)
    if not ablations:
        return
    for seed in range(1, seeds + 1):
        for method in LEGACY:
            for fwd, bwd in [(40, 140), (140, 40)]:
                yield params(method, seed, forward_updates=fwd, backward_updates=bwd)
        for method in ("d2e_clv", "d2e_ctb", "naive_clv", "naive_ctb"):
            # Compare joint grids and isolate the effect of the loss grid at fixed paths.
            for rollout in (32, 64):
                yield params(method, seed, steps=rollout, loss_steps=rollout, matched_grid=True)
            for loss_grid in (32, 64, 128):
                yield params(method, seed, steps=128, loss_steps=loss_grid, matched_grid=True)
            yield params(method, seed, refresh_every=1, replay_groups=32)
            yield params(method, seed, replay_mix=0.5)
        for k in (1, 64):  # k=8 is the primary run.
            yield params("draft_k", seed, draft_k=k)
        for method in LEGACY:
            # 3,600 Adam steps total, including the 300-update reference corrector.
            yield params(method, seed, cycles=20, forward_updates=65 if method == "tsbm" else 80)
        for method in ("naive_am", "naive_clv", "naive_ctb"):
            yield params(method, seed, cycles=20, forward_updates=180, backward_updates=0)
        for method in (*LEGACY, "naive_am", "naive_clv", "naive_ctb"):
            yield params(method, seed, time_budget=seconds)


def run_job(root, config):
    args = [sys.executable, "-m", "posttraining.swiss_run", "--output", str(root)]
    for key, value in config.items():
        args.append("--" + key.replace("_", "-"))
        if value is not True:
            args.append(str(value))
    subprocess.run(args, cwd=ROOT, check=True)


def find_primary(root, method):
    from .swiss_run import key_for, parser, protocol

    args = parser().parse_args(["--method", method, "--output", str(root)])
    _, config, _ = protocol(args)
    return root / "runs" / f"right_shift-{method}-l1-s1-{key_for(config)}"


def run(root, phase, seeds):
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / "sweep.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    gate_file = root / "seed1_verified.json"
    if phase == "gate":
        for method in LEGACY:
            run_job(root, params(method))
        result = verify(root, {m: find_primary(root, m) for m in LEGACY})
        write_json(gate_file, result)
        print(json.dumps(result, indent=2), flush=True)
        return
    if not gate_file.exists():
        raise RuntimeError("Run --phase gate first")
    gate = json.loads(gate_file.read_text())
    if gate["source_hash"] != fingerprint():
        raise RuntimeError(
            "Experiment code, dependencies or checkpoint changed since seed-1 validation"
        )
    stamp = root / "queue_source.json"
    if stamp.exists() and json.loads(stamp.read_text())["source_hash"] != gate["source_hash"]:
        raise RuntimeError("Output directory already contains a queue for different source code")
    write_json(stamp, {"source_hash": gate["source_hash"]})
    plan = list(jobs(seeds, phase == "all", round(gate["runs"]["tsbm"]["train_seconds"], 3)))
    journal = root / "completed.jsonl"
    finished = set()
    if journal.exists():
        finished = {
            json.dumps(json.loads(line), sort_keys=True)
            for line in journal.read_text().splitlines()
            if line
        }
    plan_path = root / "queue.json"
    write_json(plan_path, plan)
    report_args = [sys.executable, "-m", "posttraining.swiss_report", "--output", str(root)]
    primary_count = sum(1 for _ in jobs(seeds, False, 0))
    for i, config in enumerate(plan, 1):
        if i == primary_count + 1 and not (root / "primary_report_ready.json").exists():
            subprocess.run(report_args, cwd=ROOT, check=True)
            write_json(root / "primary_report_ready.json", {"completed": primary_count})
        key = json.dumps(config, sort_keys=True)
        if key in finished:
            continue
        progress = dict(
            pid=os.getpid(),
            index=i,
            total=len(plan),
            completed=i - 1,
            job=config,
            status="running",
            started_unix=time.time(),
        )
        write_json(root / "progress.json", progress)
        print(f"[{i}/{len(plan)}] {key}", flush=True)
        try:
            if fingerprint() != gate["source_hash"]:
                raise RuntimeError(
                    "Experiment source changed while running; start a fresh study directory"
                )
            run_job(root, config)
        except (RuntimeError, subprocess.CalledProcessError) as exc:
            write_json(root / "progress.json", dict(progress, status="failed", error=str(exc)))
            raise
        with journal.open("a") as out:
            out.write(key + "\n")
            out.flush()
            os.fsync(out.fileno())
        finished.add(key)
    write_json(
        root / "progress.json", dict(status="reporting", completed=len(plan), total=len(plan))
    )
    subprocess.run(
        [sys.executable, "-m", "posttraining.swiss_report", "--output", str(root)],
        cwd=ROOT,
        check=True,
    )
    write_json(
        root / "progress.json", dict(status="finished", completed=len(plan), total=len(plan))
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("gate", "primary", "all"), required=True)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/swiss30")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    run(args.output.resolve(), args.phase, args.seeds)
