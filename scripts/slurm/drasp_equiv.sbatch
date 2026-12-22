#!/bin/bash
#SBATCH --job-name=drasp-equiv
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
python scripts/drasp_equiv_stages.py --runs "$RUNS" --out "$RUNS/concept_scan/drasp_equiv_stages.json"
read -r -a EQ_ARR <<< "${EQ_ARGS:-}"
python scripts/drasp_equiv_attn.py --runs "$RUNS" --device cpu --out "${EQ_OUT:-$RUNS/concept_scan/drasp_equiv_attn.json}" "${EQ_ARR[@]}"
