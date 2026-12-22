# Interpreting components

- Measure how much attention goes to position zero. Check whether it contains a special token or part of the prompt.
- Test offset dependence before labeling a rotary term as positional.
- Compare minimal-pair predictions against a grammar baseline. Report agreement on model errors and logit differences.
- Vary both absolute position and query-key distance. Test on each template separately.
- Compare the full model and the pruned graph on the same inputs. Report their scores separately.
- Measure graph fidelity with SAE reconstruction before attributing behavior to a feature.
- Record the checkpoint, task split, configuration, and results in the run directory.
