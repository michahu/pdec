#!/bin/bash
#SBATCH --job-name=mix-pack
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
N="${SLURM_ARRAY_TASK_COUNT:-1}"
I="${SLURM_ARRAY_TASK_ID:-0}"
awk -v n="$N" -v i="$I" 'NF && (NR - 1) % n == i' "${CMDS:?}" | xargs -d '\n' -n 1 -P "${PAR:-8}" bash -c 'eval "$1"' _
