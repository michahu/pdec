source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"

export OLMICRO_PPT_ROOT="${OLMICRO_PPT_ROOT:-$REPO/runs/olmicro_ppt}"
export PDEC_PPT_ROOT="$OLMICRO_PPT_ROOT"
export C4_RAW_DIR="${C4_RAW_DIR:-$REPO/runs/ppt/data/c4_raw}"
export OLMICRO_CONFIG="${OLMICRO_CONFIG:-configs/olmicro_ppt/olmicro_275m.yaml}"
export OLMICRO_RECIPE="${OLMICRO_RECIPE:-olmicro}"
export OLMICRO_TOKENIZER="${OLMICRO_TOKENIZER:-allenai/Olmo-3-1025-7B}"
export OLMICRO_TOKENIZER_REV="${OLMICRO_TOKENIZER_REV:-a81bae42db3975be1671e27b9c9a56da1a9f980f}"
export WANDB_MODE=disabled

mkdir -p "$OLMICRO_PPT_ROOT" "$REPO/logs"
