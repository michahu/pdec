#!/bin/bash
#SBATCH --job-name=olmix-pdec
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
CONFIG="${CONFIG:-configs/minimal_pairs.yaml}"
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
OLMIX_RUNS="${OLMIX_RUNS:-runs_olmix}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PACK="${PACK:-1}"
mapfile -t LINES < "${PLAN:?set PLAN=plans/<file>.txt}"
nvidia-smi -L

run_line() {
  local KIND=$1 RUN=$2 T=$3 STEP=$4 COEF=$5 SETS=${6:-} LINE_SETS=()
  local R="$OLMIX_RUNS/150M/$RUN" NAME="${RUN//\//_}" D="$OLMIX_RUNS/decomp"
  local MODEL="$R/ckpts/step$STEP" CFG="$CONFIG"
  [ -d "$R/llama" ] && { MODEL="$R/llama/step$STEP"; CFG="${OLMO_CONFIG:-configs/olmix/minimal_pairs_olmo.yaml}"; }
  local IFS_OLD=$IFS; IFS=,; for kv in $SETS; do [ -n "$kv" ] && LINE_SETS+=(--set "$kv"); done; IFS=$IFS_OLD
  read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
  read -r -a DIAG_ARR <<< "${DIAG_ARGS:-}"
  read -r -a EXTRACT_ARR <<< "${EXTRACT_ARGS:-}"
  case $KIND in
    prune)
      local OUT="$D/$NAME/$T/step$STEP/c$COEF${SETS:+_${SETS//[=,]/-}}"
      if [ -f "$OUT/stage3.json" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$OUT"
      python -m pdec.prune --config "$CFG" --out "$OUT" --set model="$MODEL" --set task="$T" \
          --set "coef=[$COEF,$COEF,$COEF]" "${EXTRA_ARR[@]}" "${LINE_SETS[@]}" > "$OUT/stdout.txt" 2>&1 ;;
    diagnose)
      local OUT="$D/diag/$NAME/$T/step$STEP.json"
      mkdir -p "$(dirname "$OUT")"
      python -m pdec.diagnose --config "$CFG" --set model="$MODEL" --set task="$T" "${LINE_SETS[@]}" \
          --out "$OUT" "${DIAG_ARR[@]}" > "${OUT%.json}.stdout.txt" 2>&1 ;;
    extract)
      local SEL
      SEL=$(python -c "import json; print(next(r['run'] for r in json.load(open('$D/$NAME/$T/timeline.json')) if r['revision'] == 'step$STEP'))") || return 1
      python -m pdec.extract --run "$SEL" "${EXTRACT_ARR[@]}" > "$SEL/extract.stdout.txt" 2>&1 ;;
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
