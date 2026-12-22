#!/bin/bash
#SBATCH --job-name=olmix-extract
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
OLMIX_RUNS="${OLMIX_RUNS:-runs_olmix}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
ROOTS=(
  "$OLMIX_RUNS/decomp/olmo_natural_s42/sva_all"
  "$OLMIX_RUNS/decomp/olmo_olmix_s42/sva_all"
  "$OLMIX_RUNS/decomp/pythia_natural_s42/sva_all"
  "$OLMIX_RUNS/decomp/pythia_olmix_s42/sva_all"
)
root="${ROOTS[$SLURM_ARRAY_TASK_ID]}"
TEMPLATES="sva_simple,sva_nounpp,sva_rc,sva_within_rc"
python -m pdec.collect "$root" --threshold 0.95 > /dev/null || { echo "collect failed: $root"; exit 1; }
cat "$root/TIMELINE.md"
for step in ${STEPS:-2000 5000 50000}; do
  run=$(python -c "import json; print(next((r['run'] for r in json.load(open('$root/timeline.json')) if r['step'] == $step and r.get('run')), ''))")
  [ -n "$run" ] && [ -f "$run/stage3.json" ] || { echo "no selected run at step $step"; continue; }
  echo "[$(date +%T)] step $step: $run"
  { [ -f "$run/extract/ir.json" ] && [ -f "$run/extract/EVIDENCE.md" ]; } || python -m pdec.extract --run "$run" --corpus --device cpu > "$run/extract.stdout.txt" 2>&1 \
      || echo "  FAILED extract"
  [ -f "$run/transfer.json" ] || python scripts/transfer_eval.py "$run" "$TEMPLATES" --device cpu > "$run/transfer.stdout.txt" 2>&1 \
      || echo "  FAILED transfer"
  [ -f "$run/role_mass.json" ] || python scripts/role_mass.py "$run" --device cpu > "$run/role_mass.stdout.txt" 2>&1 \
      || echo "  FAILED role_mass"
  [ -f "$run/role_mass.json" ] || continue
  python scripts/ppt/circuit_semantics.py "$root" --step "$step" > /dev/null || { echo "  FAILED circuit_semantics"; continue; }
  cat "$run/semantics/circuit.py"
  [ -n "${NOBIND:-}" ] && continue
  [ -f "$run/semantics/consistency_circuit.json" ] || python scripts/consistency.py --run "$run" \
      --semantics "$run/semantics/circuit.py" --tasks "$TEMPLATES" --graphs run,full --device cpu \
      --out "$run/semantics/consistency_circuit.json" > "$run/semantics/consistency_circuit.stdout.txt" 2>&1 \
      || echo "  FAILED consistency"
  tail -n 12 "$run/semantics/consistency_circuit.stdout.txt"
done
echo "[$(date +%T)] done $root"
