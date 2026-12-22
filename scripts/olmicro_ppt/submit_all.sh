#!/bin/bash
set -euo pipefail

DRY_RUN=0
SEEDS=()
for arg in "$@"; do
  if [ "$arg" = "--dry-run" ]; then
    DRY_RUN=1
  else
    SEEDS+=("$arg")
  fi
done
[ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2)

OLMICRO_PPT_ROOT="${OLMICRO_PPT_ROOT:-./runs/olmicro_ppt}"
DATA_ROOT="$OLMICRO_PPT_ROOT/data"
mkdir -p logs

GPU_ACCT="${SLURM_GPU_ACCOUNT:-${SLURM_ACCOUNT:-}}"
CPU_ACCT="${SLURM_CPU_ACCOUNT:-${SLURM_ACCOUNT:-}}"
GPU_FLAGS=()
CPU_FLAGS=()
[ -n "$GPU_ACCT" ] && GPU_FLAGS+=(--account="$GPU_ACCT")
[ -n "$CPU_ACCT" ] && CPU_FLAGS+=(--account="$CPU_ACCT")
if [ -n "${SBATCH_EXTRA:-}" ]; then
  read -r -a EXTRA_SB <<< "$SBATCH_EXTRA"
  GPU_FLAGS+=("${EXTRA_SB[@]}")
  CPU_FLAGS+=("${EXTRA_SB[@]}")
fi

FAKE_ID=10000
sub_gpu() {
  if [ "$DRY_RUN" = "1" ]; then
    FAKE_ID=$((FAKE_ID + 1))
    echo "[dry-run #$FAKE_ID] sbatch ${GPU_FLAGS[*]} $*" >&2
    echo "$FAKE_ID"
  else
    sbatch --parsable "${GPU_FLAGS[@]}" "$@"
  fi
}

sub_cpu() {
  if [ "$DRY_RUN" = "1" ]; then
    FAKE_ID=$((FAKE_ID + 1))
    echo "[dry-run #$FAKE_ID] sbatch ${CPU_FLAGS[*]} $*" >&2
    echo "$FAKE_ID"
  else
    sbatch --parsable "${CPU_FLAGS[@]}" "$@"
  fi
}

DATA_DEP=""
if [ ! -f "$DATA_ROOT/shuff_dyck_release/tokens.bin" ] || [ ! -f "$DATA_ROOT/rand_release/tokens.bin" ] || [ ! -f "$DATA_ROOT/c4/tokens.bin" ]; then
  d=$(sub_cpu scripts/olmicro_ppt/prepare_data.sbatch)
  echo "prepare_data: $d"
  DATA_DEP="--dependency=afterok:$d"
fi

ALL_EVAL_JOBS=()
PARTIAL_ARMS=(r_sd500_blocks r_sd500_mlp r_sd500_deltanet r_sd500_attn)

for S in "${SEEDS[@]}"; do
  c4=$(ARM=c4_only SEED="$S" sub_gpu $DATA_DEP scripts/olmicro_ppt/train.sbatch)
  sd=$(ARM=formal LANG=shuff_dyck SEED="$S" sub_gpu --time=02:00:00 $DATA_DEP scripts/olmicro_ppt/train.sbatch)
  rd=$(ARM=formal LANG=rand SEED="$S" sub_gpu --time=02:00:00 $DATA_DEP scripts/olmicro_ppt/train.sbatch)

  sd_c4=$(ARM=formal_c4 LANG=shuff_dyck SEED="$S" sub_gpu --dependency=afterok:$sd scripts/olmicro_ppt/train.sbatch)
  rd_c4=$(ARM=formal_c4 LANG=rand SEED="$S" sub_gpu --dependency=afterok:$rd scripts/olmicro_ppt/train.sbatch)

  echo "seed $S stage1/full: c4_only=$c4 | sd500=$sd -> sd_c4=$sd_c4 | rand500=$rd -> rand_c4=$rd_c4"

  if [ "${WAIT_C4_COMPARE:-0}" = "1" ]; then
    PDEP="--dependency=afterok:$sd:$c4"
  else
    PDEP="--dependency=afterok:$sd"
  fi

  ARM_NAMES=(c4_only shuff_dyck500_c4 rand500_c4)
  ARM_JOBIDS=("$c4" "$sd_c4" "$rd_c4")

  for A in "${PARTIAL_ARMS[@]}"; do
    j=$(ARM=init_c4 NAME="$A" SEED="$S" sub_gpu $PDEP scripts/olmicro_ppt/train.sbatch)
    ARM_NAMES+=("$A")
    ARM_JOBIDS+=("$j")
    echo "seed $S partial:     $A=$j"
  done

  for idx in "${!ARM_NAMES[@]}"; do
    A="${ARM_NAMES[$idx]}"
    tj="${ARM_JOBIDS[$idx]}"
    ev=$(ARM="$A" SEED="$S" sub_gpu --dependency=afterok:$tj scripts/olmicro_ppt/analyze.sbatch)
    ALL_EVAL_JOBS+=("$ev")
    if [ "${SKIP_PRUNE:-0}" != "1" ]; then
      pr=$(ARM="$A" SEED="$S" sub_gpu --dependency=afterok:$tj scripts/olmicro_ppt/prune_sva.sbatch)
      ALL_EVAL_JOBS+=("$pr")
      echo "seed $S post[$A]: eval=$ev prune=$pr"
    else
      echo "seed $S post[$A]: eval=$ev"
    fi
  done
done

if [ ${#ALL_EVAL_JOBS[@]} -gt 0 ]; then
  DEP_LIST=$(IFS=:; echo "${ALL_EVAL_JOBS[*]}")
  agg=$(sub_cpu --dependency=afterany:"$DEP_LIST" scripts/olmicro_ppt/aggregate.sbatch)
  echo "aggregate: $agg"
fi
