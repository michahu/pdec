#!/bin/bash
#SBATCH --job-name=olmicro-ppt-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

SEED="${SEED:-0}"
LANG="${LANG:-shuff_dyck}"
FSTEPS="${FSTEPS:-500}"
C4STEPS="${C4STEPS:-10000}"
CKPT_MODE="${CKPT_MODE:-dense}"
DATA_ROOT="$OLMICRO_PPT_ROOT/data"
RUN_ROOT="$OLMICRO_PPT_ROOT/runs/$OLMICRO_RECIPE"

nvidia-smi -L

case "${ARM:?set ARM=formal|c4_only|formal_c4|init_c4}" in
  formal)
    OUT="$RUN_ROOT/${LANG}${FSTEPS}/s${SEED}"
    if [ -f "$OUT/summary.json" ] && [ -d "$OUT/ckpt/step${FSTEPS}" ]; then echo "done already: $OUT"; exit 0; fi
    python scripts/olmicro_ppt/train_ppt.py \
        --config "$OLMICRO_CONFIG" --stage formal --ckpt-mode "$CKPT_MODE" \
        --init-from none \
        --data-dir "$DATA_ROOT/${LANG}_release" \
        --out "$OUT" \
        --seed "$SEED" --max-steps "$FSTEPS"
    ;;
  c4_only)
    OUT="$RUN_ROOT/c4_only/s${SEED}"
    if [ -f "$OUT/summary.json" ] && [ -d "$OUT/ckpt/step${C4STEPS}" ]; then echo "done already: $OUT"; exit 0; fi
    python scripts/olmicro_ppt/train_ppt.py \
        --config "$OLMICRO_CONFIG" --stage c4 --ckpt-mode "$CKPT_MODE" \
        --init-from none \
        --data-dir "$DATA_ROOT/c4" \
        --out "$OUT" \
        --seed "$SEED" --max-steps "$C4STEPS"
    ;;
  formal_c4)
    SRC="$RUN_ROOT/${LANG}${FSTEPS}/s${SEED}/ckpt/step${FSTEPS}"
    OUT="$RUN_ROOT/${LANG}${FSTEPS}_c4/s${SEED}"
    if [ -f "$OUT/summary.json" ] && [ -d "$OUT/ckpt/step${C4STEPS}" ]; then echo "done already: $OUT"; exit 0; fi
    python scripts/olmicro_ppt/train_ppt.py \
        --config "$OLMICRO_CONFIG" --stage c4 --ckpt-mode "$CKPT_MODE" \
        --init-from "$SRC" \
        --data-dir "$DATA_ROOT/c4" \
        --out "$OUT" \
        --seed "$SEED" --max-steps "$C4STEPS"
    ;;
  init_c4)
    NAME="${NAME:?set NAME=r_sd500_blocks|r_sd500_mlp|r_sd500_deltanet|r_sd500_attn}"
    SRC="${SRC:-$RUN_ROOT/shuff_dyck${FSTEPS}/s${SEED}/ckpt/step${FSTEPS}}"
    OUT="$RUN_ROOT/${NAME}/s${SEED}"
    if [ -f "$OUT/summary.json" ] && [ -d "$OUT/ckpt/step${C4STEPS}" ]; then echo "done already: $OUT"; exit 0; fi
    CMP=()
    if [ -d "$RUN_ROOT/c4_only/s${SEED}/ckpt/step0" ]; then
      CMP=(--compare "$RUN_ROOT/c4_only/s${SEED}/ckpt/step0")
    fi
    if [ ! -f "$OUT/init/transfer.json" ]; then
      python scripts/olmicro_ppt/transfer_init.py \
          --arm "$NAME" --src "$SRC" --seed "$SEED" --out "$OUT/init" "${CMP[@]}"
    fi
    python scripts/olmicro_ppt/train_ppt.py \
        --config "$OLMICRO_CONFIG" --stage c4 --ckpt-mode "$CKPT_MODE" \
        --init-from "$OUT/init" \
        --data-dir "$DATA_ROOT/c4" \
        --out "$OUT" \
        --seed "$SEED" --max-steps "$C4STEPS"
    ;;
  *)
    echo "Unknown ARM=$ARM" >&2
    exit 1
    ;;
esac
