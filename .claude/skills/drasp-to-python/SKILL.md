---
name: drasp-to-python
description: Assemble a verified D-RASP program plus its semantics (semantics.py, NOTES.md) into an idiomatic Python program.py that predicts the next token, score it end-to-end against the original Pythia model with pdec.harness, and write a natural-language summary. Use after drasp-assign-semantics.
---

# From D-RASP + semantics to idiomatic Python

Input: `<run>/extract/program_drasp.py`, `<run>/semantics/{semantics.py,NOTES.md,harness_results.json}`.
Output: `<run>/semantics/program.py` (+ its harness score) and a `## Summary` section at the top of NOTES.md.

## Contract
```python
def predict(tokens: list[str]) -> list[str | None]:
    ...
```
Return the next predicted token or `None` at each input position.
Scored by `python -m pdec.harness --run <run> --program <run>/semantics/program.py` (or harness.sbatch):
`match_tok` (agreement with the model's argmax on scored positions), `coverage`, `match_seq`, `failures`.

## How to write it
1. **Mirror the D-RASP data flow, one function per verified variable.** `aN = aggregate(s, v=token)` with a
   hard-ish selector becomes a lookup ("the token after the previous occurrence of the current token"); with a
   soft selector, a weighted vote (`collections.Counter`). Track the mapping from variables to D-RASP IDs in `NOTES.md`.
2. **Replace `proj_to_vocab` paths by what the evidence says they do** (OV copy rate ~1 -> "output the
   aggregated token"). Unexplained paths: abstain (`None`) rather than invent behaviour, and document the gap in `NOTES.md`.
3. **The `<bos>` sink is the fallback**: when no key matches, heads attend to <bos> and the program should
   abstain or fall back to the most common prediction; make the fallback explicit.
4. **Idiomatic**: plain Python over token strings, no numpy needed, no model weights. Use named helpers.
5. **Score and compare** with the decompiled graph's fidelity (`graph_without_surrogates.acc_match_tok`). Report
   the gap: program vs graph = how much your semantics lose; graph vs model = how much pruning lost.

## Summary (top of NOTES.md)
3–6 sentences, natural language, no jargon beyond "attends", e.g. *"At this checkpoint the model completes a
repeated list by finding where the current word occurred before and copying the word that followed it. It finds
that position with one head that remembers each word's predecessor and a second head that matches ... It agrees
with the model on 93% of scored tokens; the remaining 7% are early in the repeat, where ..."* Include the numbers.
