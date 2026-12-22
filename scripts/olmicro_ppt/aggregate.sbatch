#!/bin/bash
#SBATCH --job-name=olmicro-ppt-agg
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

RES="$OLMICRO_PPT_ROOT/results"
mkdir -p "$RES"
ARMS=(c4_only shuff_dyck500_c4 r_sd500_blocks r_sd500_mlp r_sd500_deltanet r_sd500_attn rand500_c4)
SEEDS=(s0 s1 s2)
STEPS=(0 250 500 1000 2000 5000 10000)

python scripts/ppt/recipe_table.py \
    --root "$OLMICRO_PPT_ROOT/runs/$OLMICRO_RECIPE" \
    --seeds 0,1,2 \
    --arms shuff_dyck500_c4,r_sd500_blocks,r_sd500_mlp,r_sd500_deltanet,r_sd500_attn,rand500_c4 \
    --json "$RES/recipe_table.json"

python scripts/ppt/ppt_mass_loss.py \
    --ppt-root "$OLMICRO_PPT_ROOT" --recipe "$OLMICRO_RECIPE" \
    --arms "${ARMS[@]}" --seeds "${SEEDS[@]}" --steps "${STEPS[@]}" \
    --auto-subject-head --out "$RES/ppt_mass_loss.json"

if [ -s "$RES/ppt_mass_loss.json" ]; then
  python scripts/ppt/ppt_mass_loss_corr.py "$RES/ppt_mass_loss.json" \
      --metric best --seeds "${SEEDS[@]}" --steps "${STEPS[@]}" \
      --out "$RES/ppt_corr_best.json" || true
  python scripts/ppt/ppt_mass_loss_corr.py "$RES/ppt_mass_loss.json" \
      --metric best_full_attn --seeds "${SEEDS[@]}" --steps "${STEPS[@]}" \
      --out "$RES/ppt_corr_full_attn.json" || true
  python scripts/ppt/ppt_mass_loss_corr.py "$RES/ppt_mass_loss.json" \
      --metric best_deltanet --seeds "${SEEDS[@]}" --steps "${STEPS[@]}" \
      --out "$RES/ppt_corr_deltanet.json" || true
fi

python scripts/ppt/ppt_knockouts.py \
    --ppt-root "$OLMICRO_PPT_ROOT" --recipe "$OLMICRO_RECIPE" \
    --arms "${ARMS[@]}" --seeds "${SEEDS[@]}" --step 1000 --auto-heads \
    --out "$RES/ppt_knockouts.json" || true

python scripts/ppt/head_reuse.py \
    --root "$OLMICRO_PPT_ROOT" --recipe "$OLMICRO_RECIPE" \
    --seeds 0 1 2 --top 8 --out "$RES/head_reuse.json" || true

ls -lh "$RES"
