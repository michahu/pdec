#!/bin/bash
#SBATCH --job-name=olmicro-ppt-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

ARM="${ARM:?set ARM}"
SEED="${SEED:-0}"
RUN="$OLMICRO_PPT_ROOT/runs/$OLMICRO_RECIPE/$ARM/s$SEED"
C4_VAL="${C4_VAL:-$C4_RAW_DIR/c4-validation.00000-of-00008.json.gz}"
EVAL_STEPS="${EVAL_STEPS:-0,100,250,350,500,650,700,1000,2000,5000,10000}"
HEAD_STEPS="${HEAD_STEPS:-0,250,500,1000,2000,5000,10000}"
SCAN_STEPS="${SCAN_STEPS:-0 250 500 1000 2000 5000 10000}"

nvidia-smi -L

echo "[$(date +%T)] pdec.ppt.evals: $RUN"
python -m pdec.ppt.evals "$RUN" --steps "$EVAL_STEPS" --c4_val "$C4_VAL" --device cuda || exit 1

echo "[$(date +%T)] pdec.ppt.heads: $RUN"
python -m pdec.ppt.heads "$RUN" --steps "$HEAD_STEPS" --c4_val "$C4_VAL" --device cuda

OUTD="$OLMICRO_PPT_ROOT/concept_scan/$OLMICRO_RECIPE/$ARM/s$SEED"
mkdir -p "$OUTD"
for STEP in $SCAN_STEPS; do
  CK="$RUN/ckpt/step$STEP"
  [ -d "$CK" ] || continue
  [ -f "$OUTD/step$STEP.json" ] && continue
  echo "[$(date +%T)] concept_scan: $ARM s$SEED step$STEP"
  python scripts/concept_scan.py --model "$CK" --bos 0 \
      --tasks sva_simple,sva_nounpp,sva_rc,sva_within_rc \
      --concepts "${CONCEPTS:-prev_token,attend_clause_subject,attend_latest_subject,attend_main_subject}" \
      --out "$OUTD/step$STEP.json" > "$OUTD/step$STEP.stdout.txt" 2>&1 || echo "  FAILED step $STEP"
done
