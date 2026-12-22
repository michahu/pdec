#!/bin/bash
#SBATCH --job-name=pdec
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
CONFIG="${CONFIG:-configs/minimal_pairs.yaml}"
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
PACK="${PACK:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mapfile -t LINES < "${PLAN:?set PLAN=plans/<file>.txt}"
nvidia-smi -L
LAST_STAGE=$(python -c "import yaml; print(yaml.safe_load(open('$CONFIG')).get('stages', [1, 2, 3])[-1])")

run_line() {
  local KIND=$1 MODEL=$2 T=$3 REV=$4 COEF=$5 SETS=${6:-}
  local DIR="$RUNS/${MODEL##*/}/$T" LINE_SETS=()
  local IFS_OLD=$IFS; IFS=,; for kv in $SETS; do [ -n "$kv" ] && LINE_SETS+=(--set "$kv"); done; IFS=$IFS_OLD
  read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
  read -r -a DIAG_ARR <<< "${DIAG_ARGS:-}"
  read -r -a EXTRACT_ARR <<< "${EXTRACT_ARGS:---corpus}"
  case $KIND in
    prune)
      local OUT="$DIR/$REV/c$COEF${SETS:+_${SETS//[=,]/-}}"
      if [ -f "$OUT/stage$LAST_STAGE.json" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$OUT"
      python -m pdec.prune --config "$CONFIG" --out "$OUT" --set model="$MODEL" --set task="$T" \
          --set revision="$REV" --set "coef=[$COEF,$COEF,$COEF]" "${EXTRA_ARR[@]}" "${LINE_SETS[@]}" > "$OUT/stdout.txt" 2>&1 ;;
    diagnose)
      local OUT="$RUNS/diag/${MODEL##*/}/$T/$REV.json"
      if [ -f "$OUT" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$(dirname "$OUT")"
      python -m pdec.diagnose --config "$CONFIG" --set model="$MODEL" --set task="$T" --set revision="$REV" \
          --out "$OUT" "${DIAG_ARR[@]}" > "${OUT%.json}.stdout.txt" 2>&1 ;;
    extract)
      local RUN
      RUN=$(python -c "import json; print(next(r['run'] for r in json.load(open('$DIR/timeline.json')) if r['revision'] == '$REV'))") || return 1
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
