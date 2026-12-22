#!/bin/bash
#SBATCH --job-name=pdec-extract
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%A_%a.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
RUN=$(python - "$RUNS/$TASK/timeline.json" "$SLURM_ARRAY_TASK_ID" <<'PY'
import json, sys
rows = json.load(open(sys.argv[1]))
idx = int(sys.argv[2])
if not (0 <= idx < len(rows)):
    raise SystemExit(f"SLURM_ARRAY_TASK_ID={idx} out of range for {len(rows)} timeline entries")
print(rows[idx]["run"])
PY
)
python -m pdec.extract --run "$RUN" --corpus
