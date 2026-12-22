#!/bin/bash
#SBATCH --job-name=olmicro-setup
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from the repo root}/scripts/olmicro_ppt/common.sh"

UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
PY="$REPO/.venv/bin/python"

echo "Installing flash-linear-attention, einops, accelerate into $REPO/.venv"
"$UV" pip install --python "$PY" flash-linear-attention einops accelerate

"$PY" -c "
import torch, transformers, fla
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from pdec.olmicro_hf import build_olmicro_config, OlmicroForCausalLM, register_olmicro
register_olmicro()
print('torch:', torch.__version__, 'transformers:', transformers.__version__, 'fla:', getattr(fla, '__version__', 'ok'))
print('CUDA available:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')
"

echo "Caching Olmicro tokenizer ($OLMICRO_TOKENIZER @ $OLMICRO_TOKENIZER_REV) into $HF_HOME"
"$PY" -c "
from transformers import AutoTokenizer
from pdec.ppt.formal import dyck_symbol_ids
tok = AutoTokenizer.from_pretrained('$OLMICRO_TOKENIZER', revision='$OLMICRO_TOKENIZER_REV')
ids, mode = dyck_symbol_ids(tok, k=64)
print('Tokenizer cached:', tok.vocab_size, 'eos:', tok.eos_token_id, 'pad:', tok.pad_token_id, 'dyck_mode:', mode)
"
