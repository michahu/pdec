#!/bin/bash
#SBATCH --job-name=ppt-analyze
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
WHAT="${WHAT:-evals heads}"
read -r -a ARGS_ARR <<< "${ARGS:-}"
for W in $WHAT; do
  python -m "pdec.ppt.$W" "${RUN:?set RUN to a run dir}" "${ARGS_ARR[@]}"
done
