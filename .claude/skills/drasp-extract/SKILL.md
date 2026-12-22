---
name: drasp-extract
description: Produce and read the D-RASP program skeleton and evidence (pdec.extract) for a selected pruning run - program_drasp.py, ir.json, evidence.json, EVIDENCE.md. Use after pruning/selection and before assigning semantics.
---

# Extracting the D-RASP skeleton and evidence

```
python -m pdec.collect runs/<task>
sbatch --array=0-12 scripts/slurm/extract.sbatch
```

Outputs in `<run>/extract/`:
- `ir.json` stores the statements, head IDs and source references used for analysis.
- `program_drasp.py` displays the operations and their head or layer IDs.
- `EVIDENCE.md`: read this first. Fidelity of the decompiled graph, per-head attention mass on token-relation
  descriptors with example rows, a table of selector terms sorted by importance, and unembedding paths.
- `evidence.json`: the same numbers in full (offset profiles to 15, all descriptor contrasts).

## Reading the evidence
- **Fidelity** at the top: the graph you are about to explain matches the model this well. Your final Python can
  only be compared to this, not to 100%.
- **Term importance** (KL when the term is removed): explain terms in decreasing order until the remaining ones
  together are negligible (< 5% of the summed importance). Terms near 0 are kept by pruning noise.
- **offset R²** close to 1: the term is (almost) a function of the query–key distance only - typically `bias`
  on one side and `rot`. Read the offset profile: a peak at 1 = previous token, a decay = recency bias.
- **descriptor contrasts** (in standard deviations): `after_same_tok` high = induction-style matching (the key's
  previous token equals the query token); `same_tok` = duplicate-token detection; `bos` = sink.
- **token bilinear** (token-origin `pass` terms): `diag=argmax` near 1 means "query token == key token" in the
  weights themselves, independent of data.
- **Unembedding paths**: OV copy rate near 1 means `proj_to_vocab(aggregate(..., v=token))` promotes the attended
  token itself (copying).
- **corpus** lines (with `--corpus`): what the same head does on natural text in the original model. Use it to
  name heads in general terms ("previous-token head") but do not let it override task-distribution evidence.

If fidelity of the decompiled graph is poor (match < 0.8), go back to drasp-prune (lower coef) rather than
explaining a graph that does not describe the model.
