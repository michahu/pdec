#!/bin/bash
#SBATCH --job-name=olmix-fetch
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
export HF_HUB_ENABLE_HF_TRANSFER=0
python scripts/olmix/fetch_data.py "$@"
