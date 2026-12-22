#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
source scripts/olmicro/common.sh

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
fi

mkdir -p logs plans

python scripts/make_plan.py diagnose \
  --models olmicro-275m olmicro-450m olmicro-810m olmicro-1.4b olmicro-2.7b \
  --tasks "${OLMICRO_TASKS[@]}" \
  --revisions main > plans/olmicro_scale_diag.txt

python scripts/make_plan.py prune \
  --models olmicro-275m olmicro-450m olmicro-810m olmicro-1.4b olmicro-2.7b \
  --tasks "${OLMICRO_TASKS[@]}" \
  --revisions main \
  --coefs 3e-5 1e-4 3e-4 > plans/olmicro_scale_prune.txt

python scripts/make_plan.py diagnose \
  --models olmicro-275m \
  --tasks sva_all blimp_anaphor_number_agreement blimp_determiner_noun_agreement_1 \
  --revisions "${OLMICRO_275M_REVISIONS[@]}" > plans/olmicro_275m_traj_diag.txt

python scripts/make_plan.py prune \
  --models olmicro-275m \
  --tasks sva_all blimp_anaphor_number_agreement blimp_determiner_noun_agreement_1 \
  --revisions "${OLMICRO_275M_REVISIONS[@]}" \
  --coefs 1e-4 3e-4 1e-3 > plans/olmicro_275m_traj_prune.txt

N_SD=$(wc -l < plans/olmicro_scale_diag.txt)
N_SP=$(wc -l < plans/olmicro_scale_prune.txt)
N_TD=$(wc -l < plans/olmicro_275m_traj_diag.txt)
N_TP=$(wc -l < plans/olmicro_275m_traj_prune.txt)

echo "Plans built:"
echo "  plans/olmicro_scale_diag.txt        ($N_SD lines)"
echo "  plans/olmicro_scale_prune.txt       ($N_SP lines)"
echo "  plans/olmicro_275m_traj_diag.txt    ($N_TD lines)"
echo "  plans/olmicro_275m_traj_prune.txt   ($N_TP lines)"

GPU_ACCT="${SLURM_GPU_ACCOUNT:-${SLURM_ACCOUNT:-}}"
CPU_ACCT="${SLURM_CPU_ACCOUNT:-${SLURM_ACCOUNT:-}}"
GPU_FLAGS=()
CPU_FLAGS=()
[ -n "$GPU_ACCT" ] && GPU_FLAGS+=(--account="$GPU_ACCT")
[ -n "$CPU_ACCT" ] && CPU_FLAGS+=(--account="$CPU_ACCT")
if [ -n "${SBATCH_EXTRA:-}" ]; then
  read -r -a EXTRA_SB <<< "$SBATCH_EXTRA"
  GPU_FLAGS+=("${EXTRA_SB[@]}")
  CPU_FLAGS+=("${EXTRA_SB[@]}")
fi

sub_cpu() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] sbatch --parsable ${CPU_FLAGS[*]} $*" >&2
    echo "0"
  else
    sbatch --parsable "${CPU_FLAGS[@]}" "$@"
  fi
}

sub_gpu() {
  if [ "$DRY_RUN" = "1" ]; then
    echo "[dry-run] sbatch --parsable ${GPU_FLAGS[*]} $*" >&2
    echo "0"
  else
    sbatch --parsable "${GPU_FLAGS[@]}" "$@"
  fi
}

DL_JOB=$(sub_cpu scripts/olmicro/download_models.sbatch)
echo "Download job: $DL_JOB"

DEP=()
if [ "$DRY_RUN" = "0" ] && [ -n "$DL_JOB" ]; then
  DEP=(--dependency="afterok:${DL_JOB}")
fi

SCAN_JOB=$(sub_gpu "${DEP[@]}" scripts/olmicro/concept_scan.sbatch)
echo "Concept scan job (5 sizes): $SCAN_JOB"

EQUIV_JOB=$(sub_gpu "${DEP[@]}" scripts/olmicro/drasp_equiv.sbatch)
echo "Cross-scale equivalence job: $EQUIV_JOB"

PACK_DIAG=3
ARR_SD=$(( (N_SD + PACK_DIAG - 1) / PACK_DIAG - 1 ))
DIAG_JOB=$(PLAN=plans/olmicro_scale_diag.txt PACK=$PACK_DIAG sub_gpu "${DEP[@]}" --array=0-$ARR_SD --time=02:00:00 scripts/olmicro/scale_plan.sbatch)
echo "Scale diagnose job: $DIAG_JOB"

ARR_TD=$(( (N_TD + PACK_DIAG - 1) / PACK_DIAG - 1 ))
TDIAG_JOB=$(PLAN=plans/olmicro_275m_traj_diag.txt PACK=$PACK_DIAG sub_gpu "${DEP[@]}" --array=0-$ARR_TD --time=02:00:00 scripts/olmicro/scale_plan.sbatch)
echo "275m trajectory diagnose job: $TDIAG_JOB"

ARR_SP=$(( N_SP - 1 ))
PRUNE_JOB=$(PLAN=plans/olmicro_scale_prune.txt PACK=1 sub_gpu "${DEP[@]}" --array=0-$ARR_SP%16 scripts/olmicro/scale_plan.sbatch)
echo "Scale prune job: $PRUNE_JOB"

ARR_TP=$(( N_TP - 1 ))
TPRUNE_JOB=$(PLAN=plans/olmicro_275m_traj_prune.txt PACK=1 sub_gpu "${DEP[@]}" --array=0-$ARR_TP%16 scripts/olmicro/scale_plan.sbatch)
echo "275m trajectory prune job: $TPRUNE_JOB"
