#!/bin/bash
set -euo pipefail
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2)
PDEC_PPT_ROOT="${PDEC_PPT_ROOT:-./runs/ppt}"
R="$PDEC_PPT_ROOT/runs/release"
STEPS="${EVAL_STEPS:-0,250,500,1000,2000,4000,6000,8000,10000}"
HSTEPS="${HEAD_STEPS:-0 250 500 1000 2000 10000}"
read -r -a SBATCH_ARR <<< "${SBATCH_EXTRA:-}"
[ -n "${SLURM_ACCOUNT:-}" ] && SBATCH_ARR=("--account=$SLURM_ACCOUNT" "${SBATCH_ARR[@]}")
sub() { sbatch --parsable "${SBATCH_ARR[@]}" "$@"; }
DEP=""
if [ ! -d "$PDEC_PPT_ROOT/data/tokenized/rand_release" ]; then
  d=$(LANGS=rand RECIPE=release C4="" sub --time=01:00:00 scripts/ppt/prepare_data.sbatch)
  echo "data $d"; DEP="--dependency=afterok:$d"
fi
for S in "${SEEDS[@]}"; do
  f=$(ARM=formal LANG=rand RECIPE=release SEED="$S" sub --time=01:30:00 $DEP scripts/ppt/train.sbatch)
  fc=$(ARM=formal_c4 LANG=rand RECIPE=release SEED="$S" sub --dependency=afterok:$f scripts/ppt/train.sbatch)
  ev=$(RUN="$R/rand500_c4/s$S" WHAT=evals ARGS="--steps $STEPS" sub --dependency=afterok:$fc scripts/ppt/analyze.sbatch)
  hd=$(RUN="$R/rand500_c4/s$S" WHAT=heads ARGS="--steps ${HSTEPS// /,}" sub --dependency=afterok:$fc scripts/ppt/analyze.sbatch)
  cs=$(ARM=rand500_c4 RECIPE=release SEED="$S" STEPS="$HSTEPS" sub --dependency=afterok:$fc scripts/ppt/concept_scan.sbatch)
  N=$(wc -l < plans/ppt_release_rand_diag_1k.txt)
  dg=$(PLAN=plans/ppt_release_rand_diag_1k.txt RECIPE=release SEED="$S" PACK=4 sub --dependency=afterok:$fc \
       --array=0-$(( (N + 3) / 4 - 1 )) scripts/ppt/plan.sbatch)
  N=$(wc -l < plans/ppt_release_rand_prune_1k.txt)
  pr=$(PLAN=plans/ppt_release_rand_prune_1k.txt RECIPE=release SEED="$S" PACK=2 sub --dependency=afterok:$fc \
       --array=0-$(( (N + 1) / 2 - 1 )) scripts/ppt/plan.sbatch)
  ex=$(ROOTS="$PDEC_PPT_ROOT/decomp_release_s$S/rand500_c4/*" sub --dependency=afterany:$pr scripts/ppt/collect_extract.sbatch)
  echo "seed $S: rand500 $f -> c4 $fc | evals $ev heads $hd cscan $cs | diagnose $dg prune $pr extract $ex"
done
