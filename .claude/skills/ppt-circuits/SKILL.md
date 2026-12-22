---
name: ppt-circuits
description: Interpret formal-language pre-pretraining (Hu et al. 2025, arXiv 2502.19249) with the decompilation pipeline - train Pythia-160m with and without Shuffle-Dyck pre-pretraining (the paper's code, dense checkpoints), track behaviour and per-head bracket/agreement roles over training (pdec.ppt), decompile Dyck and agreement circuits at chosen checkpoints, and compare what forms in each arm. Use when working on the pre-pretraining study or its runs under $PDEC_PPT_ROOT.
---

# Circuits with and without pre-pretraining

Compare the roles learned on Shuffle Dyck with those used on agreement tasks after C4 training.

## Arms (scripts/ppt/train.sbatch; `$PDEC_PPT_ROOT`, default `./runs/ppt`)
| arm | stage 1 | stage 2 | purpose |
|---|---|---|---|
| `c4_only/s<seed>` | – | C4 10k | baseline (same seed: same init RNG, same C4 order) |
| `shuff_dyck500` → `shuff_dyck500_c4` | Shuffle Dyck 500 | C4 10k | full parameter transfer (Hu et al. 2025) |
| `r_sd500_blocks` | Shuffle Dyck 500 | C4 10k | transfer transformer blocks only (embeddings re-initialized) |
| `r_sd500_mlp` | Shuffle Dyck 500 | C4 10k | transfer MLPs only (attention, embeddings, LNs reset to C4-only init) |
| `rand500` → `rand500_c4` | i.i.d. uniform tokens 0..63 (k=64), 500 | C4 10k | random-token control: same symbols and steps, no structure (`scripts/ppt/submit_rand_arms.sh`) |

Read checkpoints under `<arm>/s<seed>/ckpt/step<N>`.

## Order of work
1. **Behaviour**: `RUN=<arm dir> sbatch scripts/ppt/analyze.sbatch` gives evals.jsonl (C4 loss, BLiMP, SVA, Dyck tasks,
   legal-close mass) and heads.npz (per-head descriptors, importance, drift). Compare arms with
   `python -m pdec.ppt.report c4_only=<dir> shuff_dyck=<dir> ... --out $PDEC_PPT_ROOT/report`, after rsyncing evals.jsonl,
   heads.npz and heads_meta.json back.
2. **Choose checkpoints from the curves, not a fixed grid.** Use the step where the arms' C4 losses separate, where
   SVA accuracy rises in each arm, and the end. Include stage-2 step 0 of the pre-pretrained arm (the Dyck model).
3. **Decompile** with the usual chain (drasp-prune → drasp-extract → drasp-assign-semantics → drasp-to-python):
   `python scripts/ppt/make_plan.py diagnose|prune --arms ... --tasks ... --steps ... --coefs ... > plans/x.txt`, then
   `PLAN=plans/x.txt PACK=4 sbatch --array=... scripts/ppt/plan.sbatch` (outputs `$PDEC_PPT_ROOT/decomp_<recipe>_s<seed>/<arm>/<task>/step<N>/c<coef>`;
   `python -m pdec.collect $PDEC_PPT_ROOT/decomp_<recipe>_s<seed>/<arm>/<task>`). Diagnose first: the LayerNorm-linearisation ceiling
   (`linear_ln_G<g>`) differs between arms and steps. Configs `configs/ppt/{dyck,minimal_pairs}.yaml` set `bos: false`.
4. **Bind concepts** (drasp-concepts): `unmatched_open`, `bracket_partner`, `stack_top`, `uniform_prefix` for Dyck
   tasks, plus the agreement concepts from the SVA runs. The key test is whether the *same head* binds a bracket
   concept at stage-2 step 0 and an agreement concept later, and whether its QK map persisted (`qk_cos` in heads.npz).
5. **Story** (drasp-checkpoint-diff): one STORY.md per arm, then a cross-arm comparison. Do agreement programs
   differ in structure (selectors, depth, MLP reliance) or only in timing?

## Input checks

Match the BOS setting to the training recipe and verify bracket tokenization before comparing heads. Compare stage-one and transferred checkpoints with the corresponding seed's C4 baseline.
