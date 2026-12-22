#!/bin/bash
#SBATCH --job-name=ppt-bind
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
RUN=$(python scripts/ppt/circuit_semantics.py "${ROOT:?}" --step "${STEP:-1000}")
echo "run: $RUN"; cat "$RUN/semantics/circuit.py"
python scripts/consistency.py --run "$RUN" --semantics "$RUN/semantics/circuit.py" \
    --tasks sva_simple,sva_nounpp,sva_rc,sva_within_rc --graphs run,full --device cpu \
    --out "$RUN/semantics/consistency_circuit.json" > "$RUN/semantics/consistency_circuit.stdout.txt" 2>&1
tail -n 40 "$RUN/semantics/consistency_circuit.stdout.txt"
