#!/bin/bash
#SBATCH --job-name=ppt-train
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
PPT_REPO="${PPT_REPO:-$PDEC_PPT_ROOT/pre-pretraining}"
export PPT_REPO
export WANDB_MODE=disabled
PY="$PDEC_PPT_ROOT/.venv/bin/python"
RECIPE="${RECIPE:-release}"
SEED="${SEED:-0}"
LANG="${LANG:-shuff_dyck}"
FSTEPS="${FSTEPS:-500}"
C4STEPS="${C4STEPS:-10000}"
D="$PDEC_PPT_ROOT/data/tokenized"
if [ -z "${LDIR:-}" ]; then [ "$LANG" = c4_heldout ] && LDIR="$D/c4_heldout" || LDIR="$D/${LANG}_$RECIPE"; fi
C4="$D/c4"
R="$PDEC_PPT_ROOT/runs/$RECIPE"
RUN=(--recipe "$RECIPE" --seed "$SEED")
JOB_TMP="$PDEC_PPT_ROOT/tmp/job${SLURM_JOB_ID:-$$}"
export TMPDIR="$JOB_TMP"
mkdir -p "$TMPDIR"
trap 'rm -rf "$JOB_TMP"' EXIT
cd "$PPT_REPO"
nvidia-smi -L
echo "data: $LDIR | $C4 -> $R"
case "$ARM" in
  formal)
    $PY "$REPO/scripts/ppt/run_train.py" --stage formal --model_name EleutherAI/pythia-160m --data_dir "$LDIR" \
        --output_dir "$R/$LANG$FSTEPS/s$SEED" --save_steps "$FSTEPS" --max_steps "$FSTEPS" --reinit True "${RUN[@]}" ;;
  formal_c4)
    $PY "$REPO/scripts/ppt/run_train.py" --stage c4 --model_name "$R/$LANG$FSTEPS/s$SEED/ckpt/step$FSTEPS" \
        --data_dir "$C4" --output_dir "$R/$LANG${FSTEPS}_c4/s$SEED" --save_steps 2000 --max_steps "$C4STEPS" \
        --reinit False "${RUN[@]}" ;;
  c4_only)
    $PY "$REPO/scripts/ppt/run_train.py" --stage c4 --model_name EleutherAI/pythia-160m --data_dir "$C4" \
        --output_dir "$R/c4_only/s$SEED" --save_steps 2000 --max_steps "$C4STEPS" --reinit True "${RUN[@]}" ;;
  init_c4)
    O="$R/${NAME:?}/s$SEED"
    CMP=""; [ -d "$R/c4_only/s$SEED/ckpt/step0" ] && CMP="--compare $R/c4_only/s$SEED/ckpt/step0"
    [ -f "$O/init/transfer.json" ] || $PY "$REPO/scripts/ppt/transfer_init.py" --src "${SRC:?}" --groups "${XFER:?}" \
        --seed "$SEED" --out "$O/init" $CMP
    $PY "$REPO/scripts/ppt/run_train.py" --stage c4 --ckpt sparse --model_name "$O/init" --data_dir "$C4" \
        --output_dir "$O" --save_steps "$C4STEPS" --max_steps "$C4STEPS" --reinit False "${RUN[@]}" ;;
  *) echo "unknown ARM=$ARM"; exit 1 ;;
esac
