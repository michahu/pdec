#!/bin/bash
#SBATCH --job-name=pdec-sae
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
KS=(${KS:-32})
K="${KS[$SLURM_ARRAY_TASK_ID]}"
OUT="sae/${MODEL##*/}/${REV}/k${K}"
read -r -a SAE_ARR <<< "${SAE_ARGS:-}"
python -m pdec.sae train --model "$MODEL" --revision "$REV" --k "$K" --out "$OUT" "${SAE_ARR[@]}"
