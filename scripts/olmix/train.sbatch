#!/bin/bash
#SBATCH --job-name=olmix-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
OLMIX_REPO="${OLMIX_REPO:?set OLMIX_REPO=/path/to/continual-mixing}"
export OLMIX_REPO
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi -L
"$OLMIX_REPO/.venv/bin/python" scripts/olmix/train_dense.py "$@" \
    --data_root "$PDEC_OLMIX_DATA" --num_workers "${SLURM_CPUS_PER_TASK:-4}"
