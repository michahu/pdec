#!/bin/bash
#SBATCH --job-name=olmicro-equiv
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from repo root}/scripts/olmicro/common.sh"

SIZES="${SIZES:-275m,450m,810m,1.4b,2.7b}"
REV="${REVISION:-main}"
OUT="${OUT:-$RUNS/concept_scan/drasp_equiv_olmicro_5sizes.json}"
mkdir -p "$(dirname "$OUT")"

nvidia-smi -L
python scripts/drasp_equiv_attn.py \
  --family olmicro \
  --revision "$REV" \
  --sizes "$SIZES" \
  --runs "$RUNS" \
  --device cuda \
  ${EXTRA_EQUIV_ARGS:---no_graphs} \
  --out "$OUT"
