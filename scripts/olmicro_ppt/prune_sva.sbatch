#!/bin/bash
#SBATCH --job-name=olmicro-ppt-prune
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

ARM="${ARM:?set ARM}"
SEED="${SEED:-0}"
TASK="${TASK:-sva_all}"
STEPS="${PRUNE_STEPS:-250 500 1000}"
COEFS="${COEFS:-3e-4 1e-3 3e-3}"
CFG="${PRUNE_CONFIG:-configs/olmicro_ppt/minimal_pairs.yaml}"
RUN_DIR="$OLMICRO_PPT_ROOT/runs/$OLMICRO_RECIPE/$ARM/s$SEED"
DECOMP="$OLMICRO_PPT_ROOT/decomp_${OLMICRO_RECIPE}_s$SEED/$ARM/$TASK"

nvidia-smi -L

for STEP in $STEPS; do
  CK="$RUN_DIR/ckpt/step$STEP"
  [ -d "$CK" ] || { echo "missing checkpoint $CK"; continue; }

  DIAG="$OLMICRO_PPT_ROOT/decomp_${OLMICRO_RECIPE}_s$SEED/diag/$ARM/$TASK/step$STEP.json"
  if [ ! -f "$DIAG" ]; then
    mkdir -p "$(dirname "$DIAG")"
    echo "[$(date +%T)] diagnose $ARM s$SEED step$STEP"
    python -m pdec.diagnose --config "$CFG" --set model="$CK" --set task="$TASK" \
        --out "$DIAG" > "${DIAG%.json}.stdout.txt" 2>&1 || echo "  FAILED diagnose step $STEP"
  fi

  for COEF in $COEFS; do
    OUT="$DECOMP/step$STEP/c$COEF"
    [ -f "$OUT/stage3.json" ] && { echo "done: $OUT"; continue; }
    mkdir -p "$OUT"
    echo "[$(date +%T)] prune $ARM s$SEED step$STEP c$COEF"
    python -m pdec.prune --config "$CFG" --out "$OUT" --set model="$CK" --set task="$TASK" \
        --set "coef=[$COEF,$COEF,$COEF]" > "$OUT/stdout.txt" 2>&1 || echo "  FAILED prune $OUT"
  done
done

python -m pdec.collect "$DECOMP" --threshold "${THRESHOLD:-0.95}" || true
if [ -f "$DECOMP/timeline.json" ]; then
  for STEP in $STEPS; do
    SEL=$(python -c "import json; rows=[r for r in json.load(open('$DECOMP/timeline.json')) if r.get('step')==$STEP and r.get('run')]; print(rows[0]['run'] if rows else '')")
    [ -n "$SEL" ] || continue
    { [ -f "$SEL/extract/ir.json" ] && [ -f "$SEL/extract/EVIDENCE.md" ]; } || python -m pdec.extract --run "$SEL" --corpus > "$SEL/extract.stdout.txt" 2>&1 || true
    [ -f "$SEL/role_mass.json" ] || python scripts/role_mass.py "$SEL" --device cuda > "$SEL/role_mass.stdout.txt" 2>&1 || true
    if [ -f "$SEL/role_mass.json" ] && [ -f "$SEL/extract/ir.json" ]; then
      python scripts/ppt/circuit_semantics.py "$DECOMP" --step "$STEP" || true
      if [ -f "$SEL/semantics/circuit.py" ] && [ ! -f "$SEL/semantics/consistency_circuit.json" ]; then
        python scripts/consistency.py --run "$SEL" --semantics "$SEL/semantics/circuit.py" \
            --tasks sva_simple,sva_nounpp,sva_rc,sva_within_rc --graphs run,full --device cuda \
            --out "$SEL/semantics/consistency_circuit.json" > "$SEL/semantics/consistency_circuit.stdout.txt" 2>&1 || true
      fi
    fi
  done
fi
