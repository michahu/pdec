#!/bin/bash
#SBATCH --job-name=mix-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
MIXCFG="${MIXCFG:-configs/mix/lego.yaml}"
NAME="${NAME:-$(basename "$MIXCFG" .yaml)}"
POLICIES=(${POLICIES:-uniform skillit})
SEED=$((SLURM_ARRAY_TASK_ID + ${SEED_OFFSET:-0}))
read -r -a EXTRA_ARR <<< "${EXTRA_SETS:-}"
for POL in "${POLICIES[@]}"; do
  TAG="${POL%%:*}"
  P="${POL#*:}"
  OUT="${RUNS_MIX:-runs_mix}/$NAME/$TAG/s$SEED"
  if [ -f "$OUT/summary.json" ]; then echo "done already: $OUT"; continue; fi
  mkdir -p "$(dirname "$OUT")"
  VAR="EXTRA_${TAG}"
  read -r -a TAG_ARR <<< "${!VAR:-}"
  python -m pdec.mix.train --config "$MIXCFG" --out "$OUT" --set policy="$P" --set seed="$SEED" \
      "${EXTRA_ARR[@]}" "${TAG_ARR[@]}" > "$OUT.log" 2>&1 &
done
wait
