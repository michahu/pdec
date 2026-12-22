#!/bin/bash
#SBATCH --job-name=pdec-prune
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
NC=${#COEFS[@]}
REV="${REVISIONS[$((SLURM_ARRAY_TASK_ID / NC))]}"
COEF="${COEFS[$((SLURM_ARRAY_TASK_ID % NC))]}"
OUT="$RUNS/$TASK/$REV/c$COEF"
if [ -f "$OUT/stage3.json" ]; then echo "done already: $OUT"; exit 0; fi
read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
python -m pdec.prune --config "$CONFIG" --out "$OUT" \
    --set revision="$REV" --set "coef=[$COEF,$COEF,$COEF]" "${EXTRA_ARR[@]}"
