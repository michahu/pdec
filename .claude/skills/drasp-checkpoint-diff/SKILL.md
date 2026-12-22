---
name: drasp-checkpoint-diff
description: Compare decompiled programs across Pythia training checkpoints - align variables by function using cross-checkpoint harness scores, describe when and how the algorithm changes, and write runs/<task>/STORY.md. Use once two or more checkpoints have program.py / NOTES.md.
---

# How the program changes during training

Inputs: `runs/<task>/TIMELINE.md` (pdec.collect), and per checkpoint `extract/program_drasp.py`,
`semantics/{semantics.py,program.py,NOTES.md,harness_results.json}`.
Output: `runs/<task>/STORY.md`.

## 1. Align by function, not by head index
Head indices are arbitrary across checkpoints: the same algorithmic role can move from L5H0 to L4H11. Align with
the harness:
- For neighbouring checkpoints A -> B, copy A's `semantics.py`, remap `SELECTORS` keys to B's candidate heads
  (the ones whose descriptor masses in B's EVIDENCE.md look similar), and score it on B:
  `python -m pdec.harness --run <B run> --semantics <copy>.py --out <B run>/semantics/from_<A rev>.json`.
- If A's predicate still passes the acceptance bar on B, it is the *same variable*; reuse its name.
- Also run A's `program.py` on B (`--program`): end-to-end agreement of the old algorithm with the new model is a
  single number per pair, ideal for a plot over training.

## 2. Classify each change between checkpoints
- **appears**: a variable/selector with no counterpart before (e.g. first checkpoint where an induction-style
  selector passes the bar)
- **sharpens**: same predicate, higher IoU / lower temperature, higher term importance
- **moves**: same predicate, different head
- **replaced**: old predicate fails on the new graph, a different one passes for the same role
- **disappears / merges**
Always cite steps and numbers. Distinguish model change from pipeline noise: if the graph's own fidelity at a
checkpoint is low, or seeds disagree (drasp-prune §3), say the change is uncertain.

## 3. STORY.md
```
| step | model task acc | graph match | program match | variables (names) | change |
...
## Phases
<step range>: <one paragraph in plain language, with numbers>
## Cross-checkpoint agreement
<A program on B matrix or the neighbour series>
## Caveats
```
Write phases in plain language for someone who has not read any D-RASP. The table is for checking.
