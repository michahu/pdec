#!/bin/bash
#SBATCH --job-name=olmicro-dl
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?submit from repo root}/scripts/olmicro/common.sh"

python - <<'PY'
import os
from huggingface_hub import snapshot_download

sizes = ["275m", "450m", "810m", "1.4b", "2.7b"]
traj_275m = [
    "stage1-step0000000", "stage1-step0001000", "stage1-step0002000",
    "stage1-step0003000", "stage1-step0005000", "stage1-step0008000",
    "stage1-step0012000", "stage1-step0020000", "stage1-step0040000",
    "stage1-step0080000", "stage1-step0161186", "stage2-step0038147",
]

for sz in sizes:
    repo = f"allenai/olmicro-{sz}-base"
    print(f"[download] {repo} @ main -> {os.environ.get('HF_HOME')}", flush=True)
    snapshot_download(repo_id=repo, revision="main")

if os.environ.get("DOWNLOAD_TRAJ", "1") == "1":
    repo = "allenai/olmicro-275m-base"
    for rev in traj_275m:
        print(f"[download] {repo} @ {rev}", flush=True)
        snapshot_download(repo_id=repo, revision=rev)
print("[download] done", flush=True)
PY
