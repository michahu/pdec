#!/bin/bash
#SBATCH --job-name=pdec-harness
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
ARGS=()
[ -f "$RUN/semantics/semantics.py" ] && ARGS+=(--semantics "$RUN/semantics/semantics.py")
[ -f "$RUN/semantics/program.py" ] && ARGS+=(--program "$RUN/semantics/program.py")
read -r -a HARNESS_ARR <<< "${HARNESS_ARGS:-}"
python -m pdec.harness --run "$RUN" "${ARGS[@]}" "${HARNESS_ARR[@]}"
