#!/bin/bash
#SBATCH --job-name=olmix-concepts
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
OLMIX_RUNS="${OLMIX_RUNS:-runs_olmix}"
STEPS="${STEPS:-512 1000 2000 3000 4000 5000 6000 8000 10000 15000 20000 30000 50000}"
CONCEPTS="${CONCEPTS:-prev_token,attend_main_subject,attend_clause_subject,attend_latest_subject,attend_latest_person}"
ITEMS="${ITEMS:-sva_simple,sva_nounpp,sva_rc,sva_within_rc,blimp_anaphor_gender_agreement,blimp_anaphor_number_agreement,blimp_distractor_agreement_relational_noun,blimp_irregular_plural_subject_verb_agreement_1,blimp_regular_plural_subject_verb_agreement_1,blimp_determiner_noun_agreement_1,blimp_determiner_noun_agreement_irregular_1,blimp_determiner_noun_agreement_with_adjective_1}"
RUN_LIST=()
for arch in olmo pythia; do for arm in natural olmix; do for s in 42 43 44; do
  RUN_LIST+=("$arch/$arm/s$s"); done; done; done
RUN="${RUN_LIST[$SLURM_ARRAY_TASK_ID]}"
R="$OLMIX_RUNS/150M/$RUN"; SUB=ckpts; [ -d "$R/llama" ] && SUB=llama
OUT="$OLMIX_RUNS/concepts/${RUN//\//_}"; mkdir -p "$OUT"
nvidia-smi -L
for st in $STEPS; do
  [ -f "$OUT/step$st.json" ] && continue
  echo "[$(date +%T)] step $st"
  python scripts/concept_scan.py --model "$R/$SUB/step$st" --tasks "$ITEMS" \
      --concepts "$CONCEPTS" --top "${TOP:-144}" --out "$OUT/step$st.json" > "$OUT/step$st.stdout.txt" 2>&1 || echo "FAILED step $st"
done
