#!/bin/bash
#SBATCH --job-name=olmix-post
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/slurm/common.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
RUN="${1:?run dir}"
if [[ $RUN == */olmo/* ]]; then
  python -m pdec.olmo_convert --tree "$RUN"
else
  python -c "
import sys; from pathlib import Path; from transformers import AutoTokenizer; from pdec.olmo_convert import TOKENIZER
tok = AutoTokenizer.from_pretrained(TOKENIZER)
for d in Path(sys.argv[1], 'ckpts').glob('step*'):
    if not (d / 'tokenizer.json').exists(): tok.save_pretrained(d)" "$RUN"
fi
python scripts/olmix/behaviour.py "$RUN" --device cpu
