---
name: drasp-concepts
description: Define executable concepts and test how they bind to model components across tasks and checkpoints.
---

# The concept library

Read `INDEX.md` for definitions and `lessons.md` for evaluation guidance. Use the predicates in `pdec/concepts.py`. For a new predicate, add its definition using `TEMPLATE.md` and link it from the index.

Test candidate bindings with `pdec.harness`. Keep component identities, scores, failures and conclusions in the run's `semantics/` directory. Use the same predicate when comparing models.

## When a binding "holds"
A concept holds for a component on a task when it is **consistent across the related items of that task**, not
when it passes on the pooled average:
- related items = each template of a mixed task (sva_all: simple / nounpp / rc / within_rc, scored with
  `pdec.harness --task sva_<t>` on the same run), each paradigm of a BLiMP phenomenon (anaphor_number and
  anaphor_gender for anaphor agreement), and each answer condition (singular vs plural, him- vs herself);
- in every subset: the fitted concept weight is > 0 for the head in question (selectors as [concept, C.to_bos]),
  and replacing the head's attention by the concept costs <= 0.02 pair_match (causal); feature predicates keep
  AUC >= 0.85 on the task subset;
- per-head IoU (graph and model) is supporting evidence, reported but not a gate. Record graph-only and
  model-only holding separately: a binding that holds only in the decompiled graph is a claim about the
  program, not the model.

## Binding on another model size
1. **Scan** every head of the original model on each related item and condition:
   `scripts/concept_scan.py --model <m> --tasks <items> --concepts <c1,c2:token=word,...>` (fitted [concept, to_bos]
   weights, mass on target, IoU, role profiles). Same for MLP features: `scripts/feature_scan.py --sae <dir>`
   (rank by Jaccard of "feature active" vs predicate; AUC alone favours tiny features).
2. **Align** the known bindings of the other size by role profile: `scripts/align_heads.py <scan_a> <scan_b> --heads
   L5H8 --drop bos,rest`.
3. **Verdict**: `scripts/consistency.py --run <run> --semantics <module> --tasks <items> --graphs run,full`
   applies the rule above in the run's graph and in the full model, with a <bos>-knockout control per head
   (a replacement cost <= 0.02 on a head whose knockout also costs ~0 is consistent with the concept, not evidence).

## Held-out discipline
- Concepts are defined and refined only on dev models (160m, 410m, 1b). Held-out models may be pruned and extracted
  at any time (pruning is concept-blind), but do not read their EVIDENCE.md while editing definitions.
- Freezing = a git tag `concepts-vN` on the commit whose `concepts.py` is tested. On held-out models only
  bindings may be searched (which components implement the concept), never definitions; choose bindings on the
  task's train split, report scores on its held-out split.
- A concept "absent" from a pruned graph is not absent from the model (bigger models are more redundant). Before
  claiming absence, test the concept on the unpruned model (pdec.harness with the full graph) too.

## Naming
Behavioural, model-free, snake_case: `prev_token`, `bos_sink`, `attend_to_subject`, `noun_number`. Never a head
index, a model name or a task name in a concept name. One concept = one predicate signature; variants are
parameters (`attend_to_noun(role="subject")`), not new names.
