#!/bin/bash
#SBATCH --job-name=ppt-extract
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
for root in ${ROOTS:-$PDEC_PPT_ROOT/decomp_release_s*/*/*}; do
  [ -d "$root" ] || continue
  case "$root" in */diag/*) continue;; esac
  ls -d "$root"/step*/c* >/dev/null 2>&1 || continue
  python -m pdec.collect "$root" --threshold "${THRESHOLD:-0.95}" > /dev/null || { echo "collect failed: $root"; continue; }
  task=$(basename "$root")
  for run in $(python -c "import json; print(' '.join(r['run'] for r in json.load(open('$root/timeline.json')) if r.get('run')))"); do
    [ -f "$run/stage3.json" ] || continue
    if [ ! -f "$run/extract/ir.json" ] || [ ! -f "$run/extract/EVIDENCE.md" ]; then
      echo "[$(date +%T)] extract $run"
      python -m pdec.extract --run "$run" --corpus > "$run/extract.stdout.txt" 2>&1 || echo "  FAILED extract $run"
    fi
    case $task in sva_*)
      [ -f "$run/transfer.json" ] || python scripts/transfer_eval.py "$run" sva_simple,sva_nounpp,sva_rc,sva_within_rc \
          --device cuda > "$run/transfer.stdout.txt" 2>&1 || echo "  FAILED transfer $run"
      [ -f "$run/role_mass.json" ] || python scripts/role_mass.py "$run" --device cuda > "$run/role_mass.stdout.txt" 2>&1 \
          || echo "  FAILED role_mass $run" ;;
    esac
  done
  echo "== $root"; cat "$root/TIMELINE.md"
done
