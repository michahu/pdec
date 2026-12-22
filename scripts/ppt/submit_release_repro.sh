#!/bin/bash
set -euo pipefail
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2)
PDEC_PPT_ROOT="${PDEC_PPT_ROOT:-./runs/ppt}"
R="$PDEC_PPT_ROOT/runs/release"
STEPS="${EVAL_STEPS:-0,250,500,1000,2000,4000,6000,8000,10000}"
read -r -a SBATCH_ARR <<< "${SBATCH_EXTRA:-}"
[ -n "${SLURM_ACCOUNT:-}" ] && SBATCH_ARR=("--account=$SLURM_ACCOUNT" "${SBATCH_ARR[@]}")
sub() { sbatch --parsable "${SBATCH_ARR[@]}" "$@"; }
DEP=""
if [ ! -d "$PDEC_PPT_ROOT/data/tokenized/shuff_dyck_release" ]; then
  d=$(LANGS=shuff_dyck RECIPE=release C4="" sub scripts/ppt/prepare_data.sbatch)
  echo "data $d"; DEP="--dependency=afterok:$d"
fi
for S in "${SEEDS[@]}"; do
  c=$(ARM=c4_only RECIPE=release SEED="$S" sub scripts/ppt/train.sbatch)
  f=$(ARM=formal LANG=shuff_dyck RECIPE=release SEED="$S" sub $DEP scripts/ppt/train.sbatch)
  fc=$(ARM=formal_c4 LANG=shuff_dyck RECIPE=release SEED="$S" sub --dependency=afterok:$f scripts/ppt/train.sbatch)
  ec=$(RUN="$R/c4_only/s$S" WHAT=evals ARGS="--steps $STEPS" sub --dependency=afterok:$c scripts/ppt/analyze.sbatch)
  ef=$(RUN="$R/shuff_dyck500_c4/s$S" WHAT=evals ARGS="--steps $STEPS" sub --dependency=afterok:$fc scripts/ppt/analyze.sbatch)
  echo "seed $S: c4_only $c | shuff_dyck500 $f -> c4 $fc | evals $ec $ef"
done
