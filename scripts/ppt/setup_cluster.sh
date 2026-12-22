#!/usr/bin/env bash
set -euo pipefail
PDEC_PPT_ROOT="${PDEC_PPT_ROOT:-./runs/ppt}"
PPT_GIT_URL="${PPT_GIT_URL:-https://github.com/michahu/pre-pretraining.git}"
COMMIT="${PPT_COMMIT:-5c937ca}"
mkdir -p "$PDEC_PPT_ROOT"
cd "$PDEC_PPT_ROOT"
[ -d pre-pretraining ] || git clone -q "$PPT_GIT_URL" pre-pretraining
git -C pre-pretraining checkout -q "$COMMIT"

if [ ! -x .venv/bin/python ]; then
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python .venv/bin/python "transformers==4.56.2" "trl==0.23.0" "datasets==4.2.0" fire numpy scipy \
      scikit-learn wandb
  uv pip install --python .venv/bin/python \
      "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
fi
.venv/bin/python -c "import torch, transformers, trl, flash_attn; print(torch.__version__, transformers.__version__, trl.__version__, flash_attn.__version__)"

mkdir -p data/c4_raw
for i in 0 1 2 3 4 5 6 7 8; do
  f=$(printf "c4-train.%05d-of-01024.json.gz" "$i")
  [ -f "data/c4_raw/$f" ] || curl -sSL -o "data/c4_raw/$f" "https://huggingface.co/datasets/allenai/c4/resolve/main/en/$f"
done
f=c4-validation.00000-of-00008.json.gz
[ -f "data/c4_raw/$f" ] || curl -sSL -o "data/c4_raw/$f" "https://huggingface.co/datasets/allenai/c4/resolve/main/en/$f"
ls -la data/c4_raw
