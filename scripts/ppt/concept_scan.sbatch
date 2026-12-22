#!/bin/bash
#SBATCH --job-name=ppt-cscan
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
RD="${RECIPE:-release}"
SEED="${SEED:-0}"
OUTD="$PDEC_PPT_ROOT/concept_scan/$RD/${ARM:?}/s$SEED"
mkdir -p "$OUTD"
for STEP in ${STEPS:-0 250 500 1000 2000 4000 10000}; do
  M="$PDEC_PPT_ROOT/runs/$RD/$ARM/s$SEED/ckpt/step$STEP"
  [ -d "$M" ] || continue
  [ -f "$OUTD/step$STEP.json" ] && continue
  echo "[$(date +%T)] $ARM step $STEP"
  python scripts/concept_scan.py --model "$M" --bos 0 --tasks sva_simple,sva_nounpp,sva_rc,sva_within_rc \
      --concepts "${CONCEPTS:-prev_token,attend_clause_subject,attend_latest_subject,attend_main_subject}" \
      --out "$OUTD/step$STEP.json" > "$OUTD/step$STEP.stdout.txt" 2>&1 || echo "  FAILED step $STEP"
done
