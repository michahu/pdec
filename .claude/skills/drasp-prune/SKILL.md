---
name: drasp-prune
description: Run and judge the GPU part of the Pythia decompilation pipeline - environment tests, pdec.diagnose pre-flight, the three-stage causal-pruning sweep over checkpoints and sparsity coefficients on SLURM, and selecting one faithful run per checkpoint with pdec.collect. Use before any extraction or semantics work, or when a pruning run fails.
---

# Pruning Pythia checkpoints into sparse, faithful graphs

## 0. Environment (once per machine)
```
srun --cpus-per-task=4 --mem=32G --time=1:00:00 scripts/setup_env.sh
srun --cpus-per-task=4 --mem=32G --time=0:30:00 .venv/bin/python -m pytest -q tests
```
Never run installs, tests or any python beyond file inspection on a login node: use a CPU job (srun / sbatch).
All tests must pass: they check that the decomposed forward equals the HF forward and that each stage's
initialisation reproduces the previous stage exactly. If they fail, stop and fix code; nothing downstream is
meaningful otherwise. Pass your cluster `--account`/`--partition` to `sbatch` or set defaults in `scripts/slurm/common.sh`.

## 1. Pre-flight (per checkpoint)
```
sbatch --array=0-12 scripts/slurm/diagnose.sbatch
```
Read `runs/diag/<task>/<rev>.json`:
- `real_ln_max_logit_diff` must be < 1e-3 (implementation check).
- `real_ln.orig_acc_task_tok`: the model's own accuracy. If low (e.g. < 0.3 on induction), the behaviour does not
  exist yet at this checkpoint: still prune (the circuit for "what the model does instead" is interesting) but
  flag it.
- `linear_ln_G<g>.acc_match_tok` (`pair_match` and `logit_diff_recovered` on minimal-pair tasks): fidelity lost by
  linearising LayerNorm *before any pruning*, with g position groups. This is the ceiling for everything
  downstream. Want >= 0.95. `--groups 1 2 4 8 16` tests several; pick the smallest g that reaches the bar and set
  `position_groups` in the config. Long-sequence tasks (induction) are fine with 2; short template tasks
  (minimal pairs) need per-position groups because the residual norm changes over the first ~10 positions.
- `top_heads`: known induction / previous-token heads; useful later to sanity-check the circuit.

Minimal-pair tasks (SVA `sva_*`, BLiMP `blimp_*`; data from `scripts/get_data.sh`) use
`configs/minimal_pairs.yaml` and the plan-file launcher, which packs several runs per GPU (L40S / A100):
```
python scripts/make_plan.py prune --models pythia-160m pythia-410m --tasks sva_simple blimp_one_prefix \
    --coefs 3e-5 1e-4 3e-4 1e-3 > plans/x.txt
N=$(wc -l < plans/x.txt); PLAN=plans/x.txt PACK=4 sbatch --array=0-$(( (N+3)/4 - 1 )) scripts/slurm/plan.sbatch
python -m pdec.collect runs/<model>/<task>
```
For larger models, choose the corresponding minimal-pair YAML file. Check `max_stage2_edges` against the expanded graph size. Use the last completed stage recorded by `pdec.collect`.

Runs land in `runs/<model>/<task>/<revision>/c<coef>/`.

## 2. Sweep
```
sbatch --array=0-51 scripts/slurm/prune_sweep.sbatch
```
Smoke test first: `REVISIONS=step143000 COEFS=1e-4 EXTRA_SETS="--set max_steps=[300,300,300]" sbatch --array=0 ...`
and check `logs.txt`: "full graph at stage start" of stage 2 and 3 should equal the previous stage's result
(exact transitions); `kl` should rise slowly while `on` edges fall.

Coefficient: KL is per scored token in nats and the penalty is the expected number of edges, so coef ~ "nats I am
willing to lose per edge removed". 1e-4 is a good centre; widen the grid if all runs land on the same side of
the fidelity threshold.

Failure modes:
- `all edges pruned` -> coef too high.
- stage-2 `edges to prune` explodes (> ~20k) -> stage-1 graph too dense (coef too low); use a higher stage-1 coef
  (`--set coef=[3e-4,1e-4,1e-4]`).
- CUDA OOM in stage 2/3 -> lower `batch_size` (keep it divisible by `n_repeat`).
- stage-3 fidelity collapses vs stage 2 -> try a lower stage-3 coef; QK terms are cheap to keep.

## 3. Select one run per checkpoint
```
python -m pdec.collect runs/<task> --threshold 0.9
```
Picks the sparsest stage-3 graph with token-level match >= threshold (same rule as upstream). Read
`TIMELINE.md`: edges, heads and MLPs per checkpoint. A sudden change in the head set between neighbouring
checkpoints is either a real circuit change or sweep noise; rerun that checkpoint with another `seed` before
building a story on it.
