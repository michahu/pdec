#!/bin/bash
#SBATCH --job-name=olmicro-ppt-data
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

DATA_ROOT="$OLMICRO_PPT_ROOT/data"
mkdir -p "$DATA_ROOT"

TOK_ARGS=(--tokenizer "$OLMICRO_TOKENIZER" --tokenizer-revision "$OLMICRO_TOKENIZER_REV")

if [ ! -f "$DATA_ROOT/shuff_dyck_release/tokens.bin" ]; then
  echo "[$(date +%T)] Building Shuffle-Dyck (release: k=64, p=0.51, depth=8)"
  python scripts/olmicro_ppt/prepare_data.py --kind shuff_dyck --recipe release \
      --n-seq "${N_FORMAL:-20000}" --seq-len 2048 --seed 0 \
      "${TOK_ARGS[@]}" --out "$DATA_ROOT/shuff_dyck_release"
fi

if [ ! -f "$DATA_ROOT/rand_release/tokens.bin" ]; then
  echo "[$(date +%T)] Building i.i.d. random control (k=64)"
  python scripts/olmicro_ppt/prepare_data.py --kind rand --recipe release \
      --n-seq "${N_FORMAL:-20000}" --seq-len 2048 --seed 0 \
      "${TOK_ARGS[@]}" --out "$DATA_ROOT/rand_release"
fi

if [ ! -f "$DATA_ROOT/c4/tokens.bin" ]; then
  echo "[$(date +%T)] Building packed C4 dataset from $C4_RAW_DIR"
  python scripts/olmicro_ppt/prepare_data.py --kind c4 \
      --c4-glob "$C4_RAW_DIR/c4-train.0000[0-7]-of-01024.json.gz" \
      --n-seq "${N_C4:-340000}" --seq-len 2048 \
      "${TOK_ARGS[@]}" --out "$DATA_ROOT/c4"
fi

ls -lh "$DATA_ROOT"/*/tokens.bin "$DATA_ROOT"/*/meta.json
