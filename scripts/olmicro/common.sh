source "${SLURM_SUBMIT_DIR:-$(pwd)}/scripts/slurm/common.sh"

export PDEC_RUNS="${PDEC_OLMICRO_RUNS:-$REPO/runs/olmicro}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

RUNS="${RUNS:-$PDEC_RUNS}"

OLMICRO_SIZES=(275m 450m 810m 1.4b 2.7b)

OLMICRO_TASKS=(
  sva_all
  blimp_anaphor_number_agreement
  blimp_anaphor_gender_agreement
  blimp_regular_plural_subject_verb_agreement_1
  blimp_irregular_plural_subject_verb_agreement_1
  blimp_distractor_agreement_relational_noun
  blimp_determiner_noun_agreement_1
  blimp_determiner_noun_agreement_irregular_1
  blimp_determiner_noun_agreement_with_adjective_1
)

OLMICRO_275M_REVISIONS=(
  stage1-step0000000
  stage1-step0001000
  stage1-step0002000
  stage1-step0003000
  stage1-step0005000
  stage1-step0008000
  stage1-step0012000
  stage1-step0020000
  stage1-step0040000
  stage1-step0080000
  stage1-step0161186
  stage2-step0038147
  main
)

olmicro_config_for() {
  local MODEL=$1
  local SZ="${MODEL##*/olmicro-}"
  SZ="${SZ%-base}"
  echo "configs/olmicro/minimal_pairs_${SZ}.yaml"
}
