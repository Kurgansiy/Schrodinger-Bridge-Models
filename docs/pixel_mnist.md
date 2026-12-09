# Pixel-space MNIST reference DSBM

Branch `pixel-mnist` starts at fetched `origin/main` (`545622d`). Only reference
pretraining is extended; existing post-training packages are unchanged.

## Data and architecture

Official MNIST training images form the training split; the official test split
is used for validation (not an additional held-out final benchmark). Digit 3 is
the source and digit 2 the target. Marginals are independent, never paired by
index. Compressed IDX files are checked against their canonical MD5 checksums.
Pixels are float32 in [-1,1]. Optional limits select deterministic subsets by
seed, separately for each marginal; `limit=null` uses all available images.
Downloaded data is ignored by Git.

The state remains [B,784] throughout Brownian bridge matching, coupling, EM,
SW2 and Lightning. Only the drift network reshapes to [B,1,28,28]. The U-Net
uses 32/64/128 channels at 28/14/7 resolutions, residual convolutional blocks,
GroupNorm, SiLU, sinusoidal original-time embeddings, concatenated skips,
nearest-neighbor upsampling and a zero-initialized output convolution.
It predicts sqrt(remaining)*b/sigma, exactly like the MLP. The existing objective
still averages squared errors over batch and all 784 coordinates. Diffusion
variance is scalar and configurable; no pixel clipping occurs in dynamics.
Plots use a fixed [-1,1] display scale only.

`build_drift` defaults to the original MLP when architecture is omitted. Existing
Gaussian, Swiss Roll and latent Colored MNIST configurations keep their previous
model/state-dict shapes. Pixel runs can use `model.architecture=mlp`; `model.width`
then selects MLP width, and U-Net-only channel fields are ignored. No objective,
EMA, alternating projection, sampler, or trainer implementation was changed.

## Preparation and training

In the existing `sbm` Conda environment, install the project if not already
installed (`python -m pip install -e .`). No torchvision dependency is needed.
Prepare data on a node with internet access before submitting GPU work:

```bash
python - <<'PY'
from dsbm_pretrain.datasets.pixel_mnist.dataset import PixelMNIST
for split in ('train', 'validation'):
    PixelMNIST('data/pixel_mnist', split=split, download=True)
PY

python scripts/train_dsbm.py --config-name dsbm/pixel_mnist \
  training.accelerator=gpu data.train.download=false
```

Default training is 8 cycles, 100 updates per direction/cycle, batch 32,
256 coupling paths, 32 EM steps and variance=1. These are initial settings,
not tuned performance recommendations. Set `algorithm.variance=...` explicitly
for alternative reference diffusion; do not change it when resuming.

A small reproducible CPU execution test:

```bash
python scripts/train_dsbm.py --config-name dsbm/pixel_mnist \
  training.cycles=1 data.train.limit=16 data.validation.limit=8 \
  data.train.download=false algorithm.batch_size=2 \
  algorithm.steps_per_projection=1 algorithm.coupling_size=8 \
  algorithm.coupling_sde_steps=2 algorithm.validation_sde_steps=2 \
  metrics.projections=4 output_dir=outputs/pixel_mnist_smoke
```

Use a fresh output directory for new runs. `checkpoints/best.ckpt` and
`last.ckpt` retain both directions, EMA, optimizers and the existing DSBM
coupling/RNG state. `selected.pt` exports both EMA direction networks and model
configuration. To resume, repeat the identical run configuration, increase
`training.cycles`, add `training.resume=/absolute/path/to/last.ckpt` and choose
a fresh `output_dir`. Existing strict resume validation applies.

Inference loading (flat states, no decoder):

```python
import torch
from dsbm_pretrain.modules.factory import build_drift
from dsbm_pretrain.sampling.sampling import load_weights, sample_sde
state = torch.load('outputs/my_run/selected.pt', weights_only=True, map_location='cpu')
net = build_drift(**state['config']['model'])
load_weights(net, 'outputs/my_run/selected.pt', direction='f')
# source: normalized [B,784] tensor; backward sampling uses direction='b'.
translated = sample_sde(net, source, state['config']['algorithm']['variance'])
images = translated.reshape(-1, 1, 28, 28)
```

Losses: `train/f_loss`, `train/b_loss`. Validation: `val/f_sw2_squared`,
`val/b_sw2_squared`, with the existing pixel-coordinate sliced Wasserstein
implementation. Each epoch saves `f_stage_XXXX.png` and `b_stage_XXXX.png`:
input images above their corresponding sampled outputs. CSV, TensorBoard and
checkpoint conventions are unchanged. No extra evaluation metrics are added.

## HSE SLURM test job

Submit from the repository root after preparing data and making Conda available:

```bash
sbatch --partition=YOUR_HSE_GPU_PARTITION scripts/slurm/pixel_mnist_test.sbatch
# Add --account=YOUR_ACCOUNT only if your cluster allocation requires it.
```

The reusable script requests `--gres=gpu:1` (any GPU type), four CPUs, 16 GB RAM,
a 30-minute limit, activates the existing environment `sbm`, and runs only a
small one-cycle test. Optional Hydra overrides follow the script filename.
If Conda is not on PATH, export `CONDA_BASE=/path/to/conda` before submission.
The repository contains no real HSE partition/account or module setup (its old
SLURM config uses a placeholder); these must be supplied for your allocation.
No cluster job has been submitted by this implementation.

## Validation and limits

Local verification: **29 tests passed** (24 existing regressions plus five pixel
checks), Ruff passed for new Python files, and the SLURM script passed `bash -n`.
The actual MNIST CPU smoke completed both projections: forward loss 0.990693,
backward loss 0.861002, forward SW2² 0.296547, backward SW2² 0.840950.
Both networks loaded from `selected.pt` and the Lightning checkpoint. Resume
completed cycle 2 in `outputs/pixel_mnist_resume_smoke/`. Source/generated PNGs
were saved in both directions; the forward grid was visually inspected.
Artifacts and CSV logs are under `outputs/pixel_mnist_smoke/` (ignored by Git).
Tests cover zero initialization, flat/grouped U-Net shapes, original-time drift
scaling in both directions, scalar-variance objective reductions, sampling,
checkpoint loading, dataset selection/normalization/reproducibility and unchanged
MLP state dictionaries for all three existing datasets. Tests use CPU; a passing small
smoke verifies execution, not digit translation quality or convergence.
No full-scale training, hyperparameter sweep, GPU benchmark or new post-training
method is included. Pixel-space SW2 is the existing metric and does not claim
semantic digit accuracy. Official validation labels are used only to select
marginals; no classifier, VAE, autoencoder or latent embedding is involved.
