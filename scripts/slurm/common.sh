REPO="${REPO:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "$REPO"
if [ -f .venv/bin/activate ]; then
  source .venv/bin/activate
fi

export PDEC_DATA="${PDEC_DATA:-$REPO/data}"
export PDEC_RUNS="${PDEC_RUNS:-$REPO/runs}"
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export PDEC_PPT_ROOT="${PDEC_PPT_ROOT:-$REPO/runs/ppt}"
export PDEC_OLMIX_DATA="${PDEC_OLMIX_DATA:-$REPO/data/datadecide}"

TASK="${TASK:-induction}"
CONFIG="${CONFIG:-configs/${TASK}.yaml}"
RUNS="${RUNS:-$PDEC_RUNS}"

REVISIONS=(${REVISIONS:-step256 step512 step1000 step1500 step2000 step3000 step4000 step6000 step8000 step16000 step33000 step66000 step143000})
COEFS=(${COEFS:-3e-5 1e-4 3e-4 1e-3})
