#!/bin/bash
#SBATCH --job-name=ppt-data
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
PPT_REPO="${PPT_REPO:-$PDEC_PPT_ROOT/pre-pretraining}"
export PPT_REPO
RECIPE="${RECIPE:-release}"
PY="$PDEC_PPT_ROOT/.venv/bin/python"
T="$PDEC_PPT_ROOT/data/tokenized"
cd "$PPT_REPO"
for LANG in ${LANGS-shuff_dyck}; do
  N="$PDEC_PPT_ROOT/data/${LANG}_$RECIPE"
  [ -f "$N/$LANG.txt" ] || $PY "$REPO/scripts/ppt/make_formal.py" --lang "$LANG" --recipe "$RECIPE" --n "${N_FORMAL:-40000}" --workers 8 --out "$N"
  [ -d "$T/${LANG}_$RECIPE" ] || $PY -m src.utils cache_data --dataset_name "$N/$LANG.txt" --out_dir "$T/${LANG}_$RECIPE"
done
if [ -n "${C4-1}" ] && [ ! -d "$T/c4" ]; then
  FILES=$(ls "$PDEC_PPT_ROOT"/data/c4_raw/c4-train.0000[0-7]-of-01024.json.gz | paste -sd, -)
  $PY -m src.utils cache_data --out_dir "$T/c4" --data_files "$FILES"
fi
if [ -n "${C4-1}" ] && [ ! -d "$T/c4_heldout" ] && [ -f "$PDEC_PPT_ROOT/data/c4_raw/c4-train.00008-of-01024.json.gz" ]; then
  $PY -m src.utils cache_data --out_dir "$T/c4_heldout" --data_files "$PDEC_PPT_ROOT/data/c4_raw/c4-train.00008-of-01024.json.gz"
fi
ls -la "$T"
