# Bundled Decompiled Programs

The bundled programs accompany the paper. D-RASP listings show the operations and their head or layer IDs. Executable Python programs and their held-out harness scores appear alongside the listings for SVA and LEGO.

## Contents

### 1. `pythia160m_sva/` — Pythia-160m Agreement (Table 1)
Final `EleutherAI/pythia-160m` checkpoint (`step143000`) decompiled on `sva_all` (9 stage-3 edges; graph vs. model pair-match `0.959`, oracle vs. model `0.949`):
- `program_drasp.py` — Stage-3 D-RASP skeleton (`L1H2` prev-token, `L2H6` query-position, `L5H8` latest-subject, `L6H4` main-subject, plus MLP readout).
- `program.py` — End-to-end Python program with symbolic attention routing and a 14-parameter fitted MLP readout (`0.956` vs. model, `0.978` vs. graph, `0.678` logit-diff correlation, recovers `19.2%` of the model's 52 grammatical errors).
- `program_symbolic.py` — Pure symbolic variant replacing the fitted readout with the grammatical rule (`0.949` vs. model, matches grammar oracle exactly).
- `harness_program.json`, `harness_program_symbolic.json` — Held-out `pdec.harness` outputs.

### 2. `ppt_sva/` — Pre-pretrained Pythia-160m Agreement (Table 1 & Figure 2)
Shuffle-Dyck (500 steps) → C4 (step 1,000), full transfer, seed 1, decompiled on `sva_all` (15 stage-3 edges; graph vs. model pair-match `0.948`, oracle vs. model `0.882`):
- `program_drasp.py` — Stage-3 D-RASP skeleton showing the conserved K-composition circuit: query-free salience head `L3H2` (`select(q=bias, k=mlp0, 'rot'/'pass')`) feeding the keys of subject head `L6H3` (Figure 2).
- `program.py` — End-to-end program with fitted MLP readout (`0.918` vs. model, `0.929` vs. graph, `0.809` logit-diff correlation, recovers `43.8%` of the model's 121 grammatical errors).
- `program_symbolic.py` — Pure symbolic variant (`0.882` vs. model).
- `harness_program.json`, `harness_program_symbolic.json` — Held-out `pdec.harness` outputs.

### 3. `lego_skillit_step30k/` — Skill-it LEGO Model (Table 1, Figure 6 & Appendix C)
6-layer, 4-head, `d=128` GPT-NeoX trained on 5-clause LEGO under Skill-it (seed 1, step 30,000; 65 stage-3 edges; graph vs. model token match `0.997`):
- `program_drasp.py` — Stage-3 D-RASP skeleton showing the conserved layer-3 own-clause lookup `L3H1` (`select(q=L2H2_out, k=L1H*_out, 'pass')`, Figure 6).
- `semantics.py` — Executable selector predicates for the LEGO attention heads.
- `program.py` — Full end-to-end program (`1.000` token match vs. model, `0.997` vs. graph).
- `program_onehop.py` — Verified-semantics-only variant (Appendix C): answers depths 0, 1, and 4 using verified heads (`L0H1`, `L0H3`, `L1H0/1/3`, `L2H2`, `L3H1`, `L3H2`) and abstains on depths 2–3 (`0.616` coverage, `100%` accuracy on answered prompts).
- `harness_program.json`, `harness_program_onehop.json` — Held-out `pdec.harness` outputs.

### 4. `olmix_table3/` — 150M Natural-Language Mixing Programs (Appendix B, Table 7)
All 12 stage-3 D-RASP skeletons for `sva_all` (seed 42) across both architectures (`olmo`, `pythia`), both mixtures (`natural` = ERM, `olmix` = OLMix), and three training steps (`2000`, `5000`, `50000`):
- `olmo_{natural,olmix}_step{2000,5000,50000}.py` (6 files)
- `pythia_{natural,olmix}_step{2000,5000,50000}.py` (6 files)

Every program contains a clause-subject head (pair-match `0.957–0.988`); three of the four step-2,000 programs exhibit the same early-training salience → subject K-composition circuit as pre-pretraining.

## Inspecting and Scoring Programs

Each end-to-end `program.py` is standalone Python that depends only on the standard library (plus `nltk` WordNet for the English SVA programs):

```python
import importlib.util

spec = importlib.util.spec_from_file_location("prog", "programs/pythia160m_sva/program.py")
prog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prog)
print(prog.choose(["<|endoftext|>", "The", " keys", " to", " the", " cabinet"], [" are", " is"]))
```

To re-score a program against a pruned run directory and its underlying checkpoint with `pdec.harness`:

```bash
python -m pdec.harness \
    --run <pruned_run_dir> \
    --program programs/pythia160m_sva/program.py \
    --out harness_program.json
```

For `programs/lego_skillit_step30k/semantics.py`, pass `--semantics programs/lego_skillit_step30k/semantics.py` instead of `--program`.
