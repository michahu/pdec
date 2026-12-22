#!/bin/bash
#SBATCH --job-name=ppt-plan
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
RECIPE="${RECIPE:-release}"; SEED="${SEED:-0}"; PACK="${PACK:-1}"
DSUF="_${RECIPE}_s$SEED"
mapfile -t LINES < "${PLAN:?set PLAN=plans/<file>.txt}"
nvidia-smi -L

run_line() {
  local KIND=$1 ARM=$2 T=$3 STEP=$4 COEF=$5 SETS=${6:-}
  local RD=$RECIPE D="$PDEC_PPT_ROOT/decomp$DSUF" LINE_SETS=()
  local IFS_OLD=$IFS; IFS=,; for kv in $SETS; do [ -n "$kv" ] && LINE_SETS+=(--set "$kv"); done; IFS=$IFS_OLD
  local MODEL="$PDEC_PPT_ROOT/runs/$RD/$ARM/s$SEED/ckpt/step$STEP" CFG=configs/ppt/minimal_pairs.yaml
  local TK="{n_context: [0, 3], bos: false}"
  case $T in dyck_*) CFG=configs/ppt/dyck.yaml; TK="{bos: false}";; esac
  read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
  read -r -a DIAG_ARR <<< "${DIAG_ARGS:-}"
  read -r -a EXTRACT_ARR <<< "${EXTRACT_ARGS:-}"
  case $KIND in
    prune)
      local OUT="$D/$ARM/$T/step$STEP/c$COEF${SETS:+_${SETS//[=,]/-}}"
      if [ -f "$OUT/stage3.json" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$OUT"
      python -m pdec.prune --config "$CFG" --out "$OUT" --set model="$MODEL" --set task="$T" \
          --set "task_kwargs=$TK" --set "coef=[$COEF,$COEF,$COEF]" "${EXTRA_ARR[@]}" "${LINE_SETS[@]}" \
          > "$OUT/stdout.txt" 2>&1 ;;
    diagnose)
      local OUT="$D/diag/$ARM/$T/step$STEP.json"
      [ -f "$OUT" ] && { echo "done already: $OUT"; return 0; }
      mkdir -p "$(dirname "$OUT")"
      python -m pdec.diagnose --config "$CFG" --set model="$MODEL" --set task="$T" --set "task_kwargs=$TK" \
          "${LINE_SETS[@]}" --out "$OUT" "${DIAG_ARR[@]}" > "${OUT%.json}.stdout.txt" 2>&1 ;;
    extract)
      local RUN
      RUN=$(python -c "import json; print(next(r['run'] for r in json.load(open('$D/$ARM/$T/timeline.json')) if r['revision'] == 'step$STEP'))") || return 1
      python -m pdec.extract --run "$RUN" "${EXTRACT_ARR[@]}" > "$RUN/extract.stdout.txt" 2>&1 ;;
  esac
}

pids=(); names=()
start=$((SLURM_ARRAY_TASK_ID * PACK))
for ((i = start; i < start + PACK && i < ${#LINES[@]}; i++)); do
  echo "[$(date +%T)] start: ${LINES[$i]}"
  run_line ${LINES[$i]} &
  pids+=($!); names+=("${LINES[$i]}")
done
fail=0
for k in "${!pids[@]}"; do
  if wait "${pids[$k]}"; then echo "[$(date +%T)] ok: ${names[$k]}"; else echo "[$(date +%T)] FAILED: ${names[$k]}"; fail=1; fi
done
exit $fail
