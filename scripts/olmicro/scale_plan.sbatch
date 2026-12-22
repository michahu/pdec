#!/bin/bash
#SBATCH --job-name=olmicro-pdec
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from repo root}/scripts/olmicro/common.sh"

PACK="${PACK:-1}"
mapfile -t LINES < "${PLAN:?set PLAN=plans/<file>.txt}"
nvidia-smi -L

run_line() {
  local KIND=$1 MODEL=$2 T=$3 REV=$4 COEF=$5 SETS=${6:-}
  local CFG="${CONFIG:-$(olmicro_config_for "$MODEL")}"
  local LAST_STAGE
  LAST_STAGE=$(python -c "import yaml; print(yaml.safe_load(open('$CFG')).get('stages', [1, 2, 3])[-1])")
  local DIR="$RUNS/${MODEL##*/}/$T"
  local LINE_SETS=()
  local IFS_OLD=$IFS; IFS=,; for kv in $SETS; do [ -n "$kv" ] && LINE_SETS+=(--set "$kv"); done; IFS=$IFS_OLD
  read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
  read -r -a DIAG_ARR <<< "${DIAG_ARGS:-}"
  read -r -a EXTRACT_ARR <<< "${EXTRACT_ARGS:---corpus}"
  case $KIND in
    prune)
      local OUT="$DIR/$REV/c$COEF${SETS:+_${SETS//[=,]/-}}"
      if [ -f "$OUT/stage$LAST_STAGE.json" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$OUT"
      python -m pdec.prune --config "$CFG" --out "$OUT" --set model="$MODEL" --set task="$T" \
          --set revision="$REV" --set "coef=[$COEF,$COEF,$COEF]" "${EXTRA_ARR[@]}" "${LINE_SETS[@]}" > "$OUT/stdout.txt" 2>&1 ;;
    diagnose)
      local OUT="$RUNS/diag/${MODEL##*/}/$T/$REV.json"
      if [ -f "$OUT" ]; then echo "done already: $OUT"; return 0; fi
      mkdir -p "$(dirname "$OUT")"
      python -m pdec.diagnose --config "$CFG" --set model="$MODEL" --set task="$T" --set revision="$REV" \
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
