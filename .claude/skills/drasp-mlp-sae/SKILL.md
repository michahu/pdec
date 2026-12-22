---
name: drasp-mlp-sae
description: Give MLP nodes of a decompiled D-RASP program semantics via sparse autoencoders - train per-layer SAEs on a Pythia checkpoint's MLP outputs (pdec.sae), check the SAE preserves the decompiled graph's fidelity, then label the task-relevant features with executable predicates from the concept library. Use when a pruned graph keeps MLPs (agreement / BLiMP tasks always do).
---

# MLP semantics with SAEs

Attention heads get Hayes et al.-style predicates (drasp-assign-semantics). MLPs get **features**: an SAE turns
`mN = mlp(...)` into sparse variables `fN_i = feature(mN, i)`, each written back along one decoder direction.
A feature whose MLP reads a single categorical variable (e.g. only `token`) is a lookup table over that variable,
i.e. native D-RASP; a feature of an MLP that mixes several inputs is described by what it writes rather than how
it is computed.

Train a separate set of SAEs for each model and checkpoint.

## 1. Train (once per model / checkpoint)
```
MODEL=EleutherAI/pythia-160m REV=step143000 KS="32" sbatch --array=0 scripts/slurm/sae.sbatch
```
Read `sae/<model>/<rev>/k<k>/metrics.json`: FVU per layer (want < 0.2) and dead fraction (want < 0.3). Use the
same k across models and record it with the run.

## 2. Does the SAE preserve the decompiled graph?
```
python -m pdec.sae eval --run <run> --sae sae/<model>/<rev>/k32
```
`sae_eval.json`: graph fidelity with each MLP replaced by its reconstruction (`sae_mlp<l>`) and with all of them
(`sae_all`). Bar: `pair_match` (or `acc_match_tok`) within 0.03 of `graph`. If one layer fails, that MLP is
explained only up to its reconstruction error; say so in NOTES.md, do not silently drop it.

## 3. Find and label task-relevant features (agent step)
For each kept MLP: which features carry the task?
```
python -m pdec.sae features --run <run> --sae sae/<model>/<rev>/k32 --attr total
```
FEATURES.md lists, per MLP, the features with the largest attribution (activation x gradient of the logit
difference inside the decompiled graph; `--attr total` propagates gradients straight-through across downstream MLPs,
whereas default `--attr direct` isolates direct `lm_head` paths), their max activation split by answer token (e.g. ' is' vs ' are' =
singular vs plural subject), and top-activating contexts on task data and on held-out Pile text.

Then, exactly as for heads:
1. Look up `drasp-concepts/INDEX.md` for an existing feature concept (`features/*.md`); try it first.
2. Otherwise write a predicate `fn(ctx) -> (T,) float` in `pdec/concepts.py` (re-exported by
   `drasp-concepts/concepts.py`) and an entry from TEMPLATE.md.
3. Score: detection AUC of the predicate against the feature's activation on held-out text *and* task data;
   causal: replace the feature by `predicate * mean active value` inside the graph and compare `pair_match` /
   logit-difference recovery to the SAE-reconstruction graph.
4. Bars: AUC >= 0.85 on both distributions; causal drop <= 0.02 `pair_match`.

## Pitfalls
- Features from Pile text may split or merge differently than the task needs; that is information, record it.
- An SAE trained on the original model is evaluated inside the *pruned* graph, whose MLP inputs include learned
  constants; large reconstruction error there (step 2) is the sign of that mismatch.
- Never label a feature from task data alone: the templates make many unrelated features look clean.
