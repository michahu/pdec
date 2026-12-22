---
name: drasp-pipeline
description: Overview and orchestration of the Pythia → D-RASP → Python decompilation pipeline (pdec). Use when starting a decompilation project, deciding what to run next, or onboarding someone; it routes to drasp-prune, drasp-extract, drasp-assign-semantics, drasp-to-python and drasp-checkpoint-diff.
---

# Decompiling Pythia checkpoints into verified Python

Goal: for a behaviour (task) and a set of Pythia checkpoints, produce for each checkpoint
1. a **D-RASP program** extracted from the weights (structure, faithful by construction, measured), then
2. **semantics** for each selector/aggregate, written as executable predicates and scored, then
3. an **idiomatic Python program**, scored end-to-end against the model, and
4. a **training story**: how the program changes across checkpoints.

The LLM (you) is the bridge between D-RASP and Python. Your job is never to guess from vibes: every name you
give a variable is backed by a number from `pdec.harness`.

## Stages and where they run

| step | command | compute | skill |
|---|---|---|---|
| 0. env + tests | `scripts/setup_env.sh` | CPU | this one |
| 1. pre-flight | `sbatch --array=0-N scripts/slurm/diagnose.sbatch` | GPU, ~1 min each | drasp-prune |
| 2. prune (3 stages) | `sbatch --array=... scripts/slurm/prune_sweep.sbatch` | GPU, 0.5–3 h each | drasp-prune |
| 3. select runs | `python -m pdec.collect runs/<task>` | CPU | drasp-prune |
| 4. extract | `sbatch --array=... scripts/slurm/extract.sbatch` | GPU, minutes | drasp-extract |
| 5. semantics | write `semantics/semantics.py`; score with `harness.sbatch` | you + short GPU jobs | drasp-assign-semantics |
| 6. python | write `semantics/program.py`; score with `harness.sbatch` | you + short GPU jobs | drasp-to-python |
| 7. story | read TIMELINE.md + per-checkpoint notes | you, CPU | drasp-checkpoint-diff |
| MLPs | `pdec.sae train / eval` (sae.sbatch), then feature labels | GPU + you | drasp-mlp-sae |
| always | look up / bind / grow concepts | you | drasp-concepts |

Use `pdec/concepts.py` to test selector and feature hypotheses. Save results under the run directory.

Steps 5–7 need no GPU except the harness scoring calls. Everything a GPU produces is plain JSON / text under
`runs/`, so the LLM steps can run anywhere the `runs/` directory is synced (copy `runs/<task>/<rev>/<run>/extract`
and `semantics` back and forth if the cluster has no Claude access).

## Directory conventions

```
runs/<task>/<revision>/c<coef>/        one pruning run (pdec.prune)
    args.json logs.txt output.json
    stage{1,2,3}.json  stage{1,2,3}.pt
    extract/  program_drasp.py ir.json evidence.json EVIDENCE.md      (pdec.extract)
    semantics/ semantics.py program.py NOTES.md harness_results.json (you + pdec.harness)
runs/<task>/timeline.json TIMELINE.md  (pdec.collect)
runs/<task>/STORY.md                   (drasp-checkpoint-diff)
runs/diag/<task>/<revision>.json       (pdec.diagnose)
```

## What the decompiled graph is (read once)

- Stage 1 prunes component edges (which head/MLP reads which). Stage 2 splits heads by value path
  (`attn_output-5-1-attn_output-3-2-wte` = token, moved by L3H2, moved again by L5H1). Stage 3 splits each
  attention score into terms `select(q, k, part)`: `part='rot'` uses the rotary dimensions (query–key offset + content),
  `part='pass'` is rotary-free / NoPE (full-RoPE models omit `pass`; NoPE models omit `rot`). `bias` is a learned
  constant (query/key/value biases, ablated inputs). Pruned inputs are replaced by learned constants ("optimal ablation").
- Supported model families (`pdec.model_utils`): `gpt_neox` (Pythia), `llama` (incl. converted OLMo-1), `olmo2`, and
  `olmicro` (4:1 Gated DeltaNet + NoPE gated attention hybrid). Position 0 (<bos>/<eos>) often acts as an attention
  sink and gets dedicated norm statistics (`position_groups: 2` on long-context tasks, `8` on short minimal pairs).
- Fidelity numbers (`acc_match_tok`, `kl_div`) always compare against the **original** model.

## Ground rules
- Never report a semantic label without the harness number that supports it.
- A program for one task is a claim about that task's distribution only; say so. Generic-text behaviour of a head
  (the `--corpus` profiles) is supporting evidence, not part of the program.
- Prefer one complete, verified checkpoint over many half-done ones. Do the final checkpoint first, then walk
  backwards in training time, reusing names when the harness says the same predicate still fits.
- Code: `pdec/` (package), `tests/`, `configs/`, `scripts/slurm/`. The upstream reference implementation (GPT-2,
  toy tasks) is https://github.com/lacoco-lab/decompiling_transformers (not imported).
