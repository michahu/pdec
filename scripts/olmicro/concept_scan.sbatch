#!/bin/bash
#SBATCH --job-name=olmicro-scan
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from repo root}/scripts/olmicro/common.sh"

SZ="${OLMICRO_SIZES[$SLURM_ARRAY_TASK_ID]}"
MODEL="allenai/olmicro-${SZ}-base"
REV="${REVISION:-main}"
OUT_DIR="$RUNS/concept_scan/olmicro-${SZ}-base/${REV}"
mkdir -p "$OUT_DIR"

echo "[scan] model=$MODEL revision=$REV -> $OUT_DIR"
nvidia-smi -L

python scripts/concept_scan.py --model "$MODEL" --revision "$REV" \
  --tasks sva_simple,sva_nounpp,sva_rc,sva_within_rc \
  --concepts attend_clause_subject,attend_main_subject,attend_latest_subject,attend_latest_person,prev_token \
  --out "$OUT_DIR/sva.json"

python scripts/concept_scan.py --model "$MODEL" --revision "$REV" \
  --tasks blimp_regular_plural_subject_verb_agreement_1,blimp_irregular_plural_subject_verb_agreement_1,blimp_distractor_agreement_relational_noun \
  --concepts attend_clause_subject,attend_main_subject,attend_latest_subject,prev_token \
  --out "$OUT_DIR/blimp_sva.json"

python scripts/concept_scan.py --model "$MODEL" --revision "$REV" \
  --tasks blimp_anaphor_number_agreement,blimp_anaphor_gender_agreement \
  --concepts attend_latest_person,attend_latest_subject,attend_main_subject,prev_token \
  --out "$OUT_DIR/anaphor.json"

python scripts/concept_scan.py --model "$MODEL" --revision "$REV" \
  --tasks blimp_determiner_noun_agreement_1,blimp_determiner_noun_agreement_irregular_1,blimp_determiner_noun_agreement_with_adjective_1 \
  --concepts prev_token,attend_recent_noun \
  --out "$OUT_DIR/detnoun.json"
