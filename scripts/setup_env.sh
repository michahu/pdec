#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e ".[dev]"

if ! grep -q 'export HF_HOME=' .venv/bin/activate; then
  echo 'export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"' >> .venv/bin/activate
fi

mkdir -p logs runs
.venv/bin/python -c "import nltk; nltk.download('wordnet'); nltk.download('names')"
bash scripts/get_data.sh
.venv/bin/python -m pytest -q tests
