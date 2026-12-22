---
name: drasp-assign-semantics
description: Give meaning to a decompiled D-RASP program - write each important selector term and head selector as an executable numpy predicate (semantics.py), score them with pdec.harness against the decompiled graph and the original model, iterate, and record verified names in NOTES.md. Use after drasp-extract, for each checkpoint.
---

# Assigning semantics to D-RASP selectors

You turn `select(q=a3, k=token, part='rot')` into something like *"key is the token right after an earlier
occurrence of the query token"*, but only after showing it, with numbers, on held-out data.

Inputs: `<run>/extract/EVIDENCE.md` (read first), `program_drasp.py`, `evidence.json`.
Outputs: `<run>/semantics/semantics.py`, `<run>/semantics/NOTES.md`, `<run>/semantics/harness_results.json`.

## Procedure

0. **Library first.** Read `.claude/skills/drasp-concepts/SKILL.md` and `INDEX.md`. For every head below, try the
   existing concepts before writing anything new (`import pdec.concepts as C`, or `import concepts as C` via the
   skill shim). Record measurements in the run directory. Use drasp-mlp-sae for MLP nodes.
1. **Triage.** From the term table, list terms by importance; select the smallest set covering >= 95% of the
   summed importance. Group them by head. Heads whose terms are all negligible get a uniform/sink note only.
2. **Bottom-up: values.** For every `aggregate`, state what it moves using its value chain (`v=token` moved by a
   head that attends to the previous position = "previous token"). Do this for upstream layers first: the meaning
   of a downstream `select(q=a3, ...)` depends on what `a3` carries.
3. **Hypothesise each important term** from the evidence: offset R² / profile -> positional; descriptor contrasts
   -> token relations; token bilinear -> lexical identity; `bias` on a side -> that side contributes nothing
   input-dependent. Write it as a function in `TERMS`.
4. **Compose head selectors.** For each head with important terms, write the head-level attention logic in
   `SELECTORS` (the sum of its terms' semantics, with rough relative weights; the harness fits one temperature).
5. **Score.** `RUN=<run> sbatch scripts/slurm/harness.sbatch` (or `python -m pdec.harness --run <run>
   --semantics <run>/semantics/semantics.py` on a GPU node). Read `harness_results.json`.
6. **Iterate** on the worst-scoring important items (at most ~3 rounds each). Look at the evidence again, not at
   the score alone; a better-scoring but less general predicate (e.g. hard-coding token lists from the task) is
   worse unless the evidence is genuinely lexical.
7. **Record** in `NOTES.md` (format below). Items that do not reach the bar are recorded as *unexplained* with
   their score; never silently drop them.

## Acceptance bars
On minimal-pair tasks (SVA, BLiMP; `objective: pair_kl`) read `pair_match` wherever `acc_match_tok` appears below.

- term: `r2_row_centered` >= 0.6 for terms in the 95% set
- selector: `attn_iou` >= 0.7 and `replaced_alone.acc_match_tok` within 0.02 of `graph_without_surrogates`
- all selectors together: `all_selectors_replaced.acc_match_tok` within 0.05 of `graph_without_surrogates`

## semantics.py API

```python
import numpy as np



def prev_token(ctx):
    return (ctx.offset == 1).astype(float)

def key_follows_copy_of_query(ctx):
    return (ctx.prev_ids[None, :] == ctx.ids[:, None]).astype(float)

def to_bos(ctx):
    return (ctx.j == 0).astype(float) + 0 * ctx.i

TERMS = {
    "L4H6|bias|wte|rot": prev_token,
}
SELECTORS = {
    "L4H6": lambda ctx: 4 * prev_token(ctx) + 1 * to_bos(ctx),
}
```
(The names above are illustrations of the API, not claims about Pythia.)

Write predicates in terms of **what the D-RASP variables carry**, not raw positions where avoidable: a selector
whose query is `a3` (previous token) and key is `token` is naturally `ctx.prev_ids[:, None] == ctx.ids[None, :]`.
Keep helper functions small and named; they become the vocabulary of the final Python program.

## NOTES.md format

```
graph fidelity: acc_match_tok=..., kl=...; all selectors replaced: acc_match_tok=...

## Variables
| D-RASP | name | meaning | evidence | score |
|---|---|---|---|---|
| a3 | prev_tok | token at position i-1, moved by L4H6 | L4H6 offset R² 0.93, peak at 1 | IoU 0.91, drop 0.004 |
| s7 | ... | ... | ... | r2 0.74 |

## Unexplained
| item | importance | best score | what was tried |
```

## Pitfalls
- `rot` does not mean "positional": a rot term between two token-carrying variables is content * relative
  position. Check offset R² before calling it positional.
- The `<bos>` sink: many heads park attention on position 0 when nothing matches. Model this explicitly
  (`to_bos` with a weight), otherwise IoU suffers on every non-matching query.
- Scores are on the task distribution. A predicate that is perfect there may be wrong in general; the
  `corpus` profile in EVIDENCE.md is where you check whether the name generalises.
