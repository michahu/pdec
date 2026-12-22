#!/bin/bash
set -euo pipefail
ARM="${1:?arm}"; shift
SEEDS=("$@"); [ ${#SEEDS[@]} -eq 0 ] && SEEDS=(0 1 2)
PDEC_PPT_ROOT="${PDEC_PPT_ROOT:-./runs/ppt}"
R="$PDEC_PPT_ROOT/runs/release"
HSTEPS="${HEAD_STEPS:-0 250 500 1000 2000 10000}"
DIAG="plans/ppt_release_${ARM}_diag_1k.txt"; PRUNE="plans/ppt_release_${ARM}_prune_1k.txt"
[ -f "$DIAG" ] && [ -f "$PRUNE" ] || { echo "missing $DIAG / $PRUNE"; exit 1; }
read -r -a SBATCH_ARR <<< "${SBATCH_EXTRA:-}"
[ -n "${SLURM_ACCOUNT:-}" ] && SBATCH_ARR=("--account=$SLURM_ACCOUNT" "${SBATCH_ARR[@]}")
sub() { sbatch --parsable "${SBATCH_ARR[@]}" "$@"; }
for S in "${SEEDS[@]}"; do
  v="TRAIN_DEP_$S"; DEP=""
  [ -n "${!v:-}" ] && DEP="--dependency=afterok:${!v}"
  if [ -z "$DEP" ] && [ ! -d "$R/$ARM/s$S/checkpoint-10000" ]; then echo "seed $S: $ARM not trained and no TRAIN_DEP_$S"; continue; fi
  hd=$(RUN="$R/$ARM/s$S" WHAT=heads ARGS="--steps ${HSTEPS// /,}" sub $DEP scripts/ppt/analyze.sbatch)
  cs=$(ARM="$ARM" RECIPE=release SEED="$S" STEPS="$HSTEPS" sub $DEP scripts/ppt/concept_scan.sbatch)
  N=$(wc -l < "$DIAG")
  dg=$(PLAN="$DIAG" RECIPE=release SEED="$S" PACK=4 sub $DEP --array=0-$(( (N + 3) / 4 - 1 )) scripts/ppt/plan.sbatch)
  N=$(wc -l < "$PRUNE")
  pr=$(PLAN="$PRUNE" RECIPE=release SEED="$S" PACK=2 sub $DEP --array=0-$(( (N + 1) / 2 - 1 )) scripts/ppt/plan.sbatch)
  ex=$(ROOTS="$PDEC_PPT_ROOT/decomp_release_s$S/$ARM/*" sub --dependency=afterany:$pr scripts/ppt/collect_extract.sbatch)
  echo "$ARM seed $S: heads $hd cscan $cs | diagnose $dg prune $pr extract $ex"
done
