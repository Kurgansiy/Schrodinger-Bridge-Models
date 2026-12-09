# Integration report

## Scope and provenance

Integration branch: `integration`, created directly from `origin/master`
(`b3bf538`). Imported implementation/experiment source: `origin/mdavydov`
(`2ca41b2`). The original local `main` and all existing remote-tracking branch
refs remain unchanged. This is a selective port onto master's architecture,
not a wholesale merge of the old `bridge/` training stack. Nothing is merged
into `main` or pushed automatically.

[project_specification.md](../project_specification.md) is the mathematical
source of truth. It was read before editing implementation files. No GRPO,
new exploration strategy, learned diffusion, or new mathematical objective
was introduced.

## Architectural decisions

| Area | Decision and reason |
| --- | --- |
| Package | `src/d2e_tsbm/` contains model adapters, objectives, checkpoint compatibility and a trainer. `dsbm_pretrain` and `tsbm` remain the shared foundation. |
| Training | `D2ETSBMTrainer` extends master's `TSBMTrainer`, reusing its Lightning manual optimization, source sampling, clipping, CSV/TensorBoard logging, validation and checkpoint lifecycle. It replaces only the alternating phase logic/optimizers. |
| Networks | Preserve mdavydov's two-hidden-layer SiLU residual MLPs (width 48, zero final layer), frozen pretrained forward/backward networks, and source-only scalar partition network for cTB. cLV has no partition network. |
| Forward drift | `b_theta = b_ref + sigma*u`. The sampler adapter emits `f_ref(x,t) + sqrt(1-t)*u(x,t)`, since master interprets `f` as `sqrt(1-t)*b/sigma`. |
| Backward drift | `b_reverse = b_reverse_ref + sigma*v`, evaluated at original right-endpoint time `t[n+1]`. Integration advances toward decreasing original time using positive `dt`. No extra minus sign and no `t -> 1-t` network-input conversion. |
| Diffusion | Reuse master's constant scalar or diagonal variance (`sigma**2`), including anisotropic Colored MNIST variance. Forward and reverse kernels have the same `variance*dt`; final-step noise is retained. |
| Data/rewards | Reuse master's datasets, latent preprocessing/decoder, pretrained models and `tsbm.rewards`. No duplicate data preparation or reward definition. |
| Evaluation | Reuse `TSBMEvaluation`: expected reward, reward dispersion, control energy, tilted-target SW2², target ESS; image decoding/visualization where configured. |
| Configuration | Hydra `configs/d2e_tsbm/{swiss_roll,colored_mnist,gaussians}.yaml`, plus `configs/tsbm/swiss_roll.yaml`. D2E temperature is `beta`; evaluator strength is derived as `1/beta`. |
| Outputs | New training uses timestamped `outputs/` directories. Smoke runs reject an existing output directory. Archived experiments remain in their original paths. |

## Objectives and gradient boundaries

For stored states, the forward log ratio is
`sum[u * (x_next - x - b_ref*dt)/sigma - 0.5*u²*dt]` over steps/coordinates.
The backward ratio is the **negative** of the analogous fitted/reference
ratio, evaluated at `(x_next, t_next)` with innovation
`(x - x_next - b_reverse_ref*dt)/sigma`.

`Delta = forward_ratio + backward_ratio - reward(x_terminal)/beta`.
The implementation uses this stable equal-variance formula, equivalent to
subtracting Gaussian log densities in `mdavydov/posttraining/core.py`.
Tests compare values **and parameter gradients** to independent direct
Gaussian-density calculations on a nonuniform grid with non-unit,
coordinate-dependent diffusion.

- Trajectories are sampled under `no_grad` and detached again at objective
  boundaries. No derivative through sampled states or the sampling policy.
- Forward updates differentiate only `u`, plus `log Z_eta(x0)` for cTB.
  Reference drifts, backward ratio, rewards and source inputs to the partition
  network are frozen/detached. Black-box rewards do not require derivatives.
- cLV uses unbiased within-source variance, exactly `1/[B*(K-1)]`, `K >= 2`.
  Entire groups are selected together; independent noise produces multiple
  paths from an identical source state. Variance is never pooled over sources.
- cTB minimizes `(Delta + log Z_eta(x0))²`, including the plus sign and a
  source-conditioned network, and supports `K=1`.
- Backward MLE sums the full fixed-variance Gaussian NLL over time and
  coordinates, then averages over paths. Only `v` receives gradients.
  The weighted residual MSE and normalization constant are tested explicitly.

Each epoch is a complete IPF cycle: forward cLV/cTB optimization with reversal
fixed, then reversal fitting with controller fixed. The backward phase draws
fresh source samples and new trajectories from the **updated current forward
model**. It never consumes the forward replay cache, a reference behavior law,
or EMA trajectories. Reusing this newly sampled batch during backward updates
is valid because the forward law remains fixed throughout that phase.

`behavior=current, replay_refresh=1` samples on-policy for every forward update.
With refresh > 1, forward groups become off-policy after the first update;
this is the original mdavydov trajectory-reuse behavior. `behavior=reference`
uses the existing pretrained law. No backward-anchored, prioritized,
noise-inflated or drift-perturbed exploration was added.

## Discrepancies and compatibility resolutions

1. **Scaled versus physical drift.** `master` checkpoints output
   `sqrt(remaining)*b/sigma`. mdavydov's Swiss `velocity` correctly divides by
   `sqrt(remaining)` for its unit-diffusion experiment. The generic
   `posttraining.core.from_dsbm` helper instead assumes physical-drift outputs;
   applying it directly to these scaled checkpoints would be incorrect.
   The new adapter explicitly uses master's `scaled_drift` and restores sigma,
   so this ambiguity is removed without changing the Swiss objective.
2. **Reference checkpoint identity.** The committed master Swiss checkpoint
   is cycle **2**; the published mdavydov residuals use cycle **8**. The original
   cycle-8 model is preserved inside `DSBM_Brownian_SwissRoll_ColorMNIST.zip`.
   Checkpoints may be read as `archive.zip::member.pt` without extraction.
   Legacy import checks method, unit diffusion, base cycle, exact supplied
   reference weights, and strict residual state-dict shapes. It rejects the
   cycle-2/cycle-8 combination.
3. **Checkpoint containers.** The shared loader accepts legacy
   `forward/backward` dictionaries and Lightning `ema.f/b` or `models.f/b`
   state dictionaries. Missing EMA falls back to actual model weights; all
   state loads remain strict. Native D2E checkpoints have a versioned marker,
   complete reference/controller/reversal/partition state and optimizer states.
   `load_model` restores inference without access to the original pretrained
   files. Resume rejects changed objective/training metadata. Legacy residual
   archives are weight-only warm starts, not optimizer resumes.
4. **Backward regression normalization.** The Swiss implementation uses an
   unweighted `.square().mean()` because sigma=1 and dt is uniform. For its
   d=2 unit-horizon setting, the specification's weighted MSE is exactly that
   value (up to the Gaussian normalization constant in full NLL). For other
   dimensions/diffusions, use the specified dt/variance weighting; copying the
   Swiss shortcut would be wrong. The port follows the full NLL already
   implemented in mdavydov's general `core.reversal_loss`.
5. **TSBM on-policy discrepancy, intentionally retained.** The master Colored
   MNIST configuration uses replay_refresh=50 and EMA=0.99; mdavydov's archived
   Swiss TSBM also reuses cached targets across controller updates. These are
   approximations to the strictly on-policy AM in specification §1.1.
   Existing TSBM code/configuration/results are preserved. The new TSBM Swiss
   smoke uses replay_refresh=1 and EMA=null. Any redesign of those historical
   training choices requires separate approval.
6. **TSBM reference corrector initialization.** Master obtains the reference
   terminal score from the pretrained backward network at t=1 instead of an
   extra endpoint-regression pre-fit. This uses the SB drift/conditional-score
   identity, with approximation error inherited from pretraining. It remains
   unchanged; D2E uses the full pretrained backward process directly.

## Preserved artifacts

[artifact_manifest.json](artifact_manifest.json) records SHA-256 and source
commit IDs. Verification compared file bytes against Git blobs:

- **15** master files under `data/`, `pretrained/`, `figures/`: identical.
- **27** mdavydov files under `posttraining/` plus the original baseline ZIP:
  identical, including all published arrays, plots, CSV measurements and the
  cycle-24 model archive.

Archived scripts are retained for provenance and original reproduction;
new training uses `scripts/train_d2e_tsbm.py`. Archived scripts can overwrite
their historical output paths if explicitly executed; none were run here.
The user-supplied project specification was preserved unchanged.

## Unit and integration tests

Command: `uv run pytest tests -q`.

Coverage includes Gaussian log-ratio values/gradients in both directions,
nonuniform time steps, anisotropic sigma, zero controls, cLV normalization and
source-shift invariance, cTB sign/partition gradients, beta/reward sign,
backward NLL versus weighted MSE, all stop-gradient boundaries, original-time
drift adapters, final-noise sampling, frozen reference behavior, complete
conditional groups, fresh backward-phase sampling, checkpoint containers,
legacy-reference mismatch rejection, original-core objective equivalence,
legacy Swiss sampler equivalence, native inference and resume metadata guards.

**Result: 24 passed** (20.06 s). Ruff checks passed for all new Python files
and the modified shared checkpoint loader. Inference loaded from both smoke
checkpoints reproduced saved validation endpoints within 1e-6; the strengthened
resume metadata guards accepted both real checkpoints.

## Three-method smoke tests

Command: `uv run python scripts/smoke_posttraining.py`.
Environment: CPU, Python 3.13.7, repository's frozen `uv.lock` dependencies.
Swiss Roll committed master checkpoint; seed 42; two IPF stages; two optimizer
steps per phase; batch=4; eight EM steps; 32 validation samples. TSBM uses fresh
on-policy replay and no EMA; cLV K=4; cTB K=1.

| Method | Forward loss, stages 1 → 2 | Backward loss, stages 1 → 2 | Execution |
| --- | --- | --- | --- |
| TSBM | AM 0.084416 → 0.112943 | CM 0.690113 → 0.963559 | Passed |
| cLV | 0.102336 → 0.123117 | NLL 8.167126 → 7.248556 | Passed |
| cTB | 0.415471 → 0.311862 | NLL 5.708467 → 6.584629 | Passed |

All model tensors, logged losses, generated endpoints and validation metrics
were finite. Native cLV and cTB checkpoints resumed successfully through stage
3. Detailed logs, metrics, samples and checkpoints:
`outputs/integration_smoke/20261209_140004_677862/summary.json` (local, ignored by Git).
These loss values are diagnostics, not method rankings or convergence evidence.

An additional Colored MNIST cTB CPU smoke completed one forward update and one
backward update, validation, decoded-image logging and checkpoint saving using
the existing latent decoder, red-chroma reward and anisotropic variance. It used
K=1, batch=2, two EM steps and eight validation samples. Artifacts are in
`outputs/integration_mnist_smoke/` (local, ignored by Git).
Sandbox font-cache and Lightning advisory warnings were non-fatal.

## Remaining limitations

- Independently approximated pretrained forward/backward networks and their EM
  discretizations need not be exact reversals of the same path law. Thus the
  specification's continuous-time density-cancellation identity is approximate
  for finite pretrained networks/grids. Ratios here are exact for the specified
  discrete Gaussian kernels; no unapproved correction algorithm was added.
- Full convergence/quality studies, 100-seed reproduction, GPU/MPS runs and
  full Colored MNIST training were not performed. Published MPS experimental
  results were preserved, not relabeled as new integrated-run results.
- No Gaussian pretrained model is committed in master. The new Gaussian
  config requires an explicit existing DSBM checkpoint. Generic D2E evaluation
  is shared; TSBM-specific analytical terminal-corrector metrics are not used
  for a model with no terminal corrector.
- Legacy exports lack optimizer state and a reference-file hash. Their recorded
  base cycle, model weights, architecture and original archive are used for
  compatibility; arbitrary legacy files cannot prove historical provenance.
- Resume is supported at completed IPF epoch boundaries. Mid-phase replay/RNG
  restoration is not implemented or claimed.
- Existing historical TSBM on-policy/EMA choices remain as described above.
  Optional specification extensions (learnable diffusion, backward-anchored
  replay, new exploration, GRPO) are outside this integration.
