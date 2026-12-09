#!/bin/bash
#SBATCH --job-name=pixel-mnist-dsbm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=pixel-mnist-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
# Load the site's Conda module before sbatch, or provide CONDA_BASE explicitly.
CONDA_BASE="${CONDA_BASE:-$(conda info --base)}"
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate sbm
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mnist-mpl-${SLURM_JOB_ID}"
python scripts/train_dsbm.py --config-name dsbm/pixel_mnist \
  training.accelerator=gpu training.devices=1 training.cycles=1 \
  data.train.download=false data.train.limit=32 data.validation.limit=16 \
  algorithm.batch_size=4 algorithm.steps_per_projection=2 \
  algorithm.coupling_size=16 algorithm.coupling_sde_steps=4 \
  algorithm.validation_sde_steps=4 metrics.projections=8 "$@"
