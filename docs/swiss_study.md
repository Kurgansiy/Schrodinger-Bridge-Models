# Swiss Roll post-training study

Run the following commands in the repository root on an Apple Silicon Mac with MPS. The study uses MLflow with a local SQLite database. Runs share the training protocol used for the published Swiss Roll comparison.

```bash
uv sync --group swiss
export PYTORCH_ENABLE_MPS_FALLBACK=0
uv run --group swiss python -m posttraining.swiss_sweep --phase gate --output outputs/swiss30
uv run --group swiss python -m posttraining.swiss_sweep --phase all --seeds 30 --output outputs/swiss30
uv run --group swiss mlflow ui --backend-store-uri "sqlite:///$(pwd)/outputs/swiss30/mlflow.db"
```

The first command that runs the sweep retrains TSBM and both D2E variants on seed 1. The audit checks all 24 right-side counts against the published CSV, both directed distances at cycles 6, 12 and 24, and all 4,096 baseline and final endpoints. It reads metrics and elapsed training time back from MLflow and checks the fresh-process validation receipts for all nine checkpoints. The resulting `seed1_verified.json` identifies the software and inputs. Use a new output directory when changing the study implementation or revision.

## Protocol and targets

Both frozen reference drifts come from `dsbm_brownian_baseline/results/swiss/cycle_8.pt` in the repository's checkpoint archive. The default experiment uses float32, unit diffusion and β = 1. Each stage has 80 forward Adam updates at learning rate 0.002, split over two batches of 512 source groups. The alternating methods then use 100 backward updates on 2,048 new paths. TSBM also fits its reference corrector with 300 updates before cycle 1. cLV generates four independent paths from each start. Evaluation uses the same held-out 1,024 starts, four draws per start, seed 3091, batches of 512 and 256 Euler steps. Training uses 64 Euler steps by default. Every method receives the same starts and evaluation randomness.

The target keeps the original source marginal and tilts the pretrained endpoint marginal by a factor proportional to exp(λ r). Reference scores use 16,384 independently sampled endpoints of the frozen bridge on the same held-out source support (seed 73991). The historical 4,096-point tilt and the empirical tilt of the held-out Swiss Roll data are recorded separately.

| Objective | Unscaled reward | Endpoint counted as a hit | λ |
|---|---|---|---|
| Right shift | x | x > 0 | 0, 0.5, 1, 2 |
| Inner end | Gaussian bump, width 0.30 at (0, −0.6) | Within radius 0.30 | 1, 2, 4 |
| Outer end | Gaussian bump, width 0.30 at (0, 1.9) | Within radius 0.30 | 1, 2, 4 |
| Grid lines | 1 − sin²(2πx) sin²(2πy) | Either coordinate within 0.05 of a multiple of 0.5 | 1, 2, 4 |

At λ = 0 all four objectives give the same training signal. The sweep trains this control once per method and seed. Pref has zero training steps and uses one common baseline cloud.

## Algorithms and ablations

| Method | Forward optimization | Backward optimization |
|---|---|---|
| Pref | Frozen cycle-8 bridge | Frozen |
| Naive AM | Lean adjoint matching | Frozen |
| Naive cLV / cTB | Conditional log-variance / trajectory balance, with learned source partition for cTB | Frozen |
| TSBM | Adjoint matching with terminal corrector | Corrector matching |
| DRaFT-K | Differentiable reward through last K steps, plus full-horizon control energy | Frozen |
| D2E-cLV / D2E-cTB | Conditional log-variance / trajectory balance | Reverse residual fitted by Gaussian maximum likelihood |

Each trained primary configuration uses 30 paired training seeds and 24 outer cycles. The primary panel has 13 objective/strength settings. The ablations vary one factor at a time on the historical right-shift objective at λ = 1. They compare 40/140, 80/100 and 140/40 forward/backward updates, fresh paths versus replay refreshed every 40 updates and a 50% frozen-reference mixture. We compare joint simulation/loss grids of 32, 64 and 128 steps. Separate loss-grid comparisons use the same 128-step path simulator and 32/64/128-step loss grids. Each saved policy is scored on its loss grid and on the common 256-step evaluation grid. DRaFT-K uses K of 1, 8 and 64.

The naive AM/cLV/cTB primary runs have identical optimizer-step budgets. An additional 20-cycle comparison gives the three naive and three alternating methods 3,600 optimizer updates each, including TSBM's prefit. Wall-clock comparisons use the measured seed-1 TSBM training time through stage 24, stopping at the first complete cycle reaching the budget. The CSV gives actual elapsed time and cycle count for each method. Evaluation, plotting and checkpoint I/O are excluded from training time. Use `--phase primary` for the main factorial comparison alone.

## Metrics, artifacts and recovery

The primary measure is sliced Wasserstein-1 to the independent weighted reference over 128 fixed directions. The runner also records sliced Wasserstein-2 squared, event frequency and its signed/absolute errors, unscaled mean reward, effective sample size, transport cost and control energy. It separately measures Euclidean distance from generated endpoints to their nearest real spiral point and in the opposite direction. These geometry scores use the first draw per held-out start. Grid experiments store generated and target cell masses plus residual maps.

Each MLflow run has a corresponding directory under `runs/`. It contains `metrics.csv`, endpoint arrays with source identities, maps and a restart checkpoint. Milestone checkpoints retain the optimizer, auxiliary networks, training RNG states, hyperparameters and pretraining identity via run metadata. A checkpoint and its run artifacts can be checked in a fresh process with `python -m posttraining.swiss_run --validate-checkpoint PATH`. Re-run the same sweep command after interruption. Progress is written to `progress.json`, with completed jobs in `completed.jsonl`. The output directory is local, so retain it to compute new metrics or plots later.

Generate a report from finished runs at any point with `python -m posttraining.swiss_report --output outputs/swiss30`. The report includes per-cycle means, SD and 5th–95th percentiles, final summaries, paired differences with training-seed bootstrap intervals and Holm-adjusted signed-rank tests within each objective/strength/cycle/metric. Training-seed intervals condition on the common evaluation and reference samples. English figures include reward-region frequency, distribution and geometry distances, and seed-1 endpoint densities.

For the separate low-dimensional analytical check, run `python -m posttraining.gaussian_conditional`. It fits three affine models on a Brownian reference and compares their conditional terminal means and variances at five fixed starts to N(a + 2, 1). Results are written to `outputs/swiss/gaussian_conditional/`.
