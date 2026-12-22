#!/bin/bash
#SBATCH --job-name=pdec-diag
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
REV="${REVISIONS[$SLURM_ARRAY_TASK_ID]}"
python -m pdec.diagnose --task "$TASK" --revision "$REV" --out "$RUNS/diag/$TASK/$REV.json"
