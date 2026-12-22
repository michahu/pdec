#!/bin/bash
#SBATCH --job-name=olmix-bind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
OLMIX_RUNS="${OLMIX_RUNS:-runs_olmix}"
TASKS="${TASKS:-sva_simple,sva_nounpp,sva_rc,sva_within_rc,blimp_distractor_agreement_relational_noun,blimp_irregular_plural_subject_verb_agreement_1,blimp_regular_plural_subject_verb_agreement_1}"
RUN_LIST=()
for arch in olmo pythia; do for arm in natural olmix; do for s in 42 43 44; do
  RUN_LIST+=("$arch/$arm/s$s"); done; done; done
RUN="${RUN_LIST[$SLURM_ARRAY_TASK_ID]}"
R="$OLMIX_RUNS/150M/$RUN"; SUB=ckpts; [ -d "$R/llama" ] && SUB=llama
D="$OLMIX_RUNS/bind/${RUN//\//_}"
nvidia-smi -L
for sem in $(ls "$D"/step*.py | sort -V); do
  st=$(basename "$sem" .py); out="$D/$st.json"
  [ -f "$out" ] && continue
  echo "[$(date +%T)] $st"
  python scripts/consistency.py --model "$R/$SUB/${st}" --semantics "$sem" --tasks "$TASKS" --graphs full \
      --out "$out" > "$D/$st.stdout.txt" 2>&1 || echo "FAILED $st"
done
