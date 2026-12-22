# Decompiling Training (`pdec`)

Code and bundled decompiled programs for **Decompiling Training: Conserved Circuits and the Data That Shapes When They Form**.

`pdec` decompiles pretrained and from-scratch language model checkpoints into sparse, executable D-RASP and Python programs so that circuits can be compared across training checkpoints, data interventions, and model scales.

```
checkpoint ──▶ (1) 3-stage causal pruning (pdec.prune)
           ──▶ (2) D-RASP skeleton & evidence (pdec.extract)
           ──▶ (3) executable predicates from frozen concept library (pdec.concepts)
           ──▶ (4) end-to-end Python program scored vs. model, graph & oracle (pdec.harness)
           ──▶ (5) cross-condition comparison & null baselines (scripts/)
```

## Overview

- **Multi-architecture causal pruning (`pdec/`)**: Three-stage differentiable edge and bilinear QK pruning (optimal constant ablation with exact algebraic constant folding between stages), supporting **GPT-NeoX / Pythia** (parallel residual, partial RoPE split into `rot` and `pass` terms, position-grouped LayerNorm for attention sinks), **Llama / OLMo-1** (via lossless conversion in `pdec.olmo_convert` with exact SwiGLU MLP norms), **OLMo-2**, and **Olmicro** (`allenai/olmicro`: 4:1 Gated DeltaNet + NoPE gated full-attention hybrids via `pdec.olmicro_hf`).
- **Frozen executable concept library (`pdec/concepts.py`)**: Behavioural Python predicates for attention selectors (`prev_token`, `attend_clause_subject`, `attend_latest_person`, `attend_main_subject`, Dyck bracket selectors) and MLP/SAE features (`plural_noun`, `controller_number`, `referent_gender`, etc.), tested causally in both pruned graphs and original models.
- **MLP sparse autoencoders (`pdec/sae.py`)**: Per-layer TopK (`k=32`, default) and ReLU+L1 SAEs with error-preserving direct and total-effect attribution.
- **End-to-end verification (`pdec/harness.py`)**: Scores term predicates, head selectors, SAE feature predicates, and full Python `program.py` implementations against the pruned graph, the original model, and a task/grammar oracle.
- **Bundled decompiled programs (`programs/`)**: Program artifacts from Tables 1 & 7, Figures 2 & 6, and Appendix C.

## Installation

Requires Python `>= 3.10` and PyTorch `>= 2.2` (with CUDA for GPU pruning/extraction; unit tests and many analysis scripts run on CPU).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,paper]"

python -c "import nltk; nltk.download('wordnet'); nltk.download('names')"

bash scripts/get_data.sh
```

> Alternatively, `scripts/setup_env.sh` automates environment creation (using `uv`), editable installation, data download, and running the test suite on Linux GPU machines.

## Quickstart

### 1. Run the unit test suite (CPU)
Verifies decomposition exactness against Hugging Face models (`gpt_neox`, `llama`, `olmo2`, `olmicro`), exact algebraic stage transitions, Gated DeltaNet semiseparable read matrices, `EdgeSampler`, SAEs, synthetic mixing pipelines, formal-language generators, and concept predicates:

```bash
pytest -v tests
```

### 2. Inspect and run the bundled decompiled programs
See [`programs/README.md`](programs/README.md) for the inventory of bundled programs and evaluation outputs (Table 1 SVA & LEGO end-to-end programs + Table 7 OLMix D-RASP skeletons):

```python
import importlib.util

spec = importlib.util.spec_from_file_location("prog", "programs/pythia160m_sva/program.py")
prog = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prog)
print(prog.choose(["<|endoftext|>", "The", " keys", " to", " the", " cabinet"], [" are", " is"]))
```

### 3. Run a smoke decompilation pipeline on a checkpoint
```bash
python -m pdec.diagnose --config configs/induction.yaml --groups 1 2

python -m pdec.prune --config configs/induction.yaml \
    --out runs/induction/step143000/c1e-4 \
    --set revision=step143000 --set "coef=[1e-4,1e-4,1e-4]" --set "max_steps=[300,300,300]"

python -m pdec.collect runs/induction --threshold 0.9
python -m pdec.extract --run runs/induction/step143000/c1e-4 --corpus

python -m pdec.harness --run runs/induction/step143000/c1e-4 --program <path/to/program.py>
```

Extraction writes the graph to `extract/ir.json`. The D-RASP listing displays each head and layer, while analysis reads the structured graph. PPT knockout and attention summaries use `semantics/circuit.json`. Runs without a circuit have no inferred subject head.

Evaluation resumes from `evals.jsonl` when the saved settings match. For a different configuration or a legacy file without settings, supply a separate path with `python -m pdec.ppt.evals RUN --out PATH`.

## Repository Structure

```
pdec/                     Core decompilation package
  graph.py                  Stage 1–3 configs, dangling-edge reachability graph, EdgeSampler
  forward.py                Decomposed forward pass for supported architectures
  model_utils.py            Architecture adapters, HF model loading, norm linearisation helpers
  transitions.py            Exact algebraic constant folding across pruning stages 1 -> 2 -> 3
  prune.py                  CLI: three-stage causal pruning
  diagnose.py               CLI: pre-flight exactness, accuracy, and LN-group checks
  collect.py                CLI: select sparsest faithful run per checkpoint (TIMELINE.md)
  extract.py                CLI: D-RASP skeleton (program_drasp.py) + evidence (EVIDENCE.md)
  harness.py                CLI: score terms, selectors, SAE features, and end-to-end program.py
  concepts.py               Frozen executable concept library (selectors & features)
  sae.py                    CLI: TopK / ReLU+L1 MLP sparse autoencoders & attribution
  olmo_convert.py           CLI: lossless OLMo-1 -> HF Llama weight conversion
  olmicro_hf.py             Hugging Face config/model & Gated DeltaNet read-matrix support for Olmicro
  tasks.py                  Minimal-pair (SVA, BLiMP), induction, and corpus task builders
  mix/                      Synthetic data-mixing framework (LEGO, Skill-it, ADO, EpiSelect, MDL)
  ppt/                      Formal-language pre-pretraining (Shuffle-Dyck / k-Dyck, evals, head tracking)

configs/                  YAML configs and task/shard lists
  minimal_pairs*.yaml       Pythia 160m / 410m / 1b minimal-pair pruning configs + task list
  pythia_step143000.json    Reference heads for trajectory, cross-size and null analyses
  induction.yaml            Lightweight quickstart/smoke pruning config
  mix/                      LEGO training (lego.yaml) and pruning (prune_lego.yaml) configs
  olmix/                    OLMo minimal-pair pruning config + DataDecide 5-domain shard lists
  olmicro/                  Olmicro 275m / 450m / 810m / 1.4b / 2.7b minimal-pair pruning configs
  olmicro_ppt/              Olmicro-275m Shuffle-Dyck -> C4 pre-pretraining & pruning configs
  ppt/                      Pre-pretraining Dyck and SVA minimal-pair pruning configs

scripts/                  Experiment, evaluation, and SLURM template scripts
  mix/                      LEGO formation & followup scripts
  olmix/                    150M OLMo & Pythia ERM vs. OLMix training, conversion, analysis & figure scripts
  olmicro/                  Olmicro cross-scale (275m..2.7b) & checkpoint-trajectory SLURM pipeline
  olmicro_ppt/              Self-contained 7-arm Olmicro Shuffle-Dyck -> C4 trainer, transfer init & SLURM DAG
  ppt/                      Shuffle-Dyck -> C4 training wrappers, transfer init, and circuit analysis
  slurm/                    Cluster-agnostic SLURM job templates (configure via common.sh / CLI flags)
  paper_figs.py             Regenerates core paper PDF figures from `docs/tmlr/` summary JSON tables

docs/tmlr/                Compact summary JSON tables for regenerating paper figures
programs/                 Bundled decompiled programs & harness outputs (Tables 1 & 7, Figs. 2 & 6, App. C)
tests/                    CPU unit test suite (pytest)
.claude/skills/           Agent workflow skills for iterative D-RASP interpretation
```

## Environment Variables

All Python and shell/SLURM scripts share a consistent set of environment variables with local defaults (CLI flags always take precedence):

| Variable | Default | Purpose |
|---|---|---|
| `PDEC_DATA` | `./data` | Minimal-pair datasets (`sva/`, `blimp/`) populated by `scripts/get_data.sh` |
| `PDEC_RUNS` | `./runs` | Default output root for pruning and analysis runs |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face model/dataset cache |
| `PDEC_PPT_ROOT` | `./runs/ppt` | Output root for pre-pretraining runs, evals, and decompilations |
| `PPT_REPO` | `$PDEC_PPT_ROOT/pre-pretraining` | Path to external `pre-pretraining` repo (Hu et al., 2025) |
| `PDEC_OLMIX_DATA` | `./data/datadecide` | Local directory for DataDecide `.npy` pretraining shards |
| `OLMIX_REPO` | *(required for OLMix training)* | Path to external `continual-mixing` repo (for `scripts/olmix/train_dense.py`) |

For SLURM clusters, pass your cluster account/partition at submission time (e.g., `sbatch --account=<acct> ...`) or customize defaults in `scripts/slurm/common.sh`. Logs write to `./logs/`.

## Reproducing the Paper's Studies

### 1. End-to-end Program Validation (Section 2.2, Appendix A.1 Table 1)
All three end-to-end targets (`pythia160m_sva`, `ppt_sva`, `lego_skillit_step30k`), their symbolic / one-hop companions, D-RASP skeletons, and held-out `pdec.harness` results (1,024 prompts) are bundled under [`programs/`](programs/README.md). To refit and evaluate the 14-parameter SVA readout on disjoint train/test splits (with exact McNemar's test vs. the symbolic oracle), or to train and evaluate per-layer TopK (`k=32`) MLP SAEs (used to verify LEGO MLP-5's XOR parity features):

```bash
python scripts/fit_readout.py --model EleutherAI/pythia-160m --revision step143000 \
    --program programs/pythia160m_sva/program.py
python -m pdec.sae train --model <checkpoint> --out sae/<name>/k32 --k 32
python -m pdec.sae eval --run <pruned_run_dir> --sae sae/<name>/k32
python -m pdec.sae features --run <pruned_run_dir> --sae sae/<name>/k32
```

### 2. Pre-pretraining (Section 3, Figures 2–4 & 9a, Appendix B Table 6)
Trains Pythia-160m from scratch on 500 steps of Shuffle-Dyck (or i.i.d. random tokens) followed by 10,000 steps of C4 across 5 arms (`c4_only`, `shuff_dyck500_c4` full transfer, `r_sd500_blocks`, `r_sd500_mlp`, `rand500_c4`) and seeds 0, 1, 2, then decompiles `sva_all` at C4 steps 250, 500, and 1,000.

*External dependency*: Stage-1/2 training (`make_formal.py`, `transfer_init.py`, `run_train.py`) wraps the public `pre-pretraining` codebase (Hu et al., 2025) and uses `fire` inside `$PDEC_PPT_ROOT/.venv` (set up via `scripts/ppt/setup_cluster.sh`, or set `PPT_REPO`).

```bash
$PDEC_PPT_ROOT/.venv/bin/python scripts/ppt/make_formal.py --help
$PDEC_PPT_ROOT/.venv/bin/python scripts/ppt/transfer_init.py --help

bash scripts/ppt/submit_release_repro.sh 0 1 2
bash scripts/ppt/submit_rand_arms.sh 0 1 2
bash scripts/ppt/submit_analysis.sh r_sd500_mlp 0 1 2
bash scripts/ppt/submit_analysis.sh r_sd500_blocks 0 1 2

python scripts/ppt/ppt_knockouts.py --ppt-root "$PDEC_PPT_ROOT" --out results/ppt_knockouts.json
python scripts/ppt/ppt_mass_loss.py --ppt-root "$PDEC_PPT_ROOT" --out results/ppt_mass_loss.json
python scripts/ppt/ppt_mass_loss_corr.py results/ppt_mass_loss.json --out results/ppt_corr.json
```

### 3. Data Mixing: Skill-it on LEGO (Section 4.1, Figures 5–6, Appendix C)
Self-contained inside `pdec.mix` (no external repos required). Trains 6-layer, 4-head, `d=128` GPT-NeoX models from scratch for 30,000 steps on 5-clause LEGO under Skill-it and ERM (`uniform`) across 10 paired seeds, then prunes seeds 0–2 bracketing transitions:

```bash
python -m pdec.mix.train --config configs/mix/lego.yaml --out runs_mix/lego/uniform/s0 --set policy=uniform --set seed=0
python -m pdec.mix.train --config configs/mix/lego.yaml --out runs_mix/lego/skillit/s0 --set policy=skillit --set seed=0

python scripts/mix_plan.py --help

python -m pdec.prune --config configs/mix/prune_lego.yaml \
    --out runs_mix/lego/skillit/s1/prune/step30000/c3e-3 \
    --set model=runs_mix/lego/skillit/s1/ckpt/step30000 --set "coef=[3e-3,3e-3,3e-3]"
python scripts/mix/lego_seed_table.py --runs-root runs_mix/lego --out results/lego_seed_table.json
python scripts/mix/lego_attn_early.py --runs-root runs_mix/lego skillit/s1
```

### 4. Data Mixing: OLMix on Natural Language (Section 4.2, Figures 7, 9b, 10–11, Appendix B Tables 7–8)
Trains 150M-parameter OLMo and Pythia-shaped GPT-NeoX models for 50,000 steps (1.64B tokens) on five DataDecide domains (arXiv, C4, Open-Web-Math, Reddit, StackExchange) under ERM (`natural`) and OLMix weights across seeds 42, 43, 44.

*External dependency*: Pretraining (`scripts/olmix/train_dense.py`) wraps `train.py` from the `continual-mixing` repo (`OLMIX_REPO`, with `hf_olmo` / `olmo_core`). Shards are downloaded from Hugging Face (`allenai/DataDecide-data-recipes`) via `scripts/olmix/fetch_data.py`.

```bash
python scripts/olmix/fetch_data.py --data_root "$PDEC_OLMIX_DATA" --mix_dir configs/olmix/data-mixes

python scripts/olmix/arms.py

python -m pdec.olmo_convert --tree <olmo_run_dir>

python scripts/olmix/behaviour.py --help
python scripts/olmix/heads.py --help
python scripts/olmix/heads_compare.py --help
```

### 5. Model Scale: Pythia Suite (Section 5, Figure 8)
Decompiles final (`step143000`) Hugging Face checkpoints of `EleutherAI/pythia-{160m,410m,1b}` on the pruning targets in `configs/minimal_pairs_tasks.txt` (using exact LayerNorm in Stage 1 for 410m and 1b), freezes `pdec/concepts.py`, and tests causal binding on held-out `pythia-70m` and `pythia-1.4b`:

```bash
python scripts/make_plan.py prune --models pythia-160m pythia-410m pythia-1b \
    --tasks $(grep -v '^#' configs/minimal_pairs_tasks.txt) --coefs 3e-5 1e-4 3e-4 1e-3 > plans/pythia.txt

python scripts/concept_scan.py --help
python scripts/align_heads.py --help
python scripts/consistency.py --help
python scripts/results_matrix.py --sizes pythia-70m,pythia-160m,pythia-410m,pythia-1b,pythia-1.4b runs
python scripts/drasp_equiv_attn.py --help
python scripts/conservation_nulls.py --help
```

### 6. Hybrid Architecture: Olmicro Scale & Pre-Pretraining (`allenai/olmicro`)
Extends the cross-scale (`allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base`), pretraining-trajectory (`olmicro-275m-base`), and Shuffle-Dyck $\to$ C4 pre-pretraining pipelines to Olmicro's 4:1 Gated DeltaNet + NoPE gated full-attention hybrid architecture (including `r_sd500_deltanet` and `r_sd500_attn` mixer-specific transfer arms):

```bash
bash scripts/olmicro/submit_all.sh --dry-run

bash scripts/olmicro_ppt/submit_all.sh --dry-run
```

### 7. Paper Figures
`scripts/paper_figs.py` regenerates the 6 core paper PDF figures (`ppt_attention.pdf`, `ppt_gap.pdf`, `ppt_knockout.pdf`, `lego_formation.pdf`, `olmix_speedup.pdf`, `pythia_heads.pdf`) directly from the committed summary JSON tables under `docs/tmlr/`:

```bash
python scripts/paper_figs.py --data ./docs/tmlr --out ./figures
```

For the 150M ERM vs. OLMix figures (from `runs_olmix/` behaviour logs, head-ablation maps, and concept-mass tables), run `scripts/olmix/fig_erm_olmix.py`, `scripts/olmix/fig_formation.py`, `scripts/olmix/fig_formation_delta.py`, and `scripts/olmix/fig_heads.py`.

## Claude Code Skills (`.claude/skills/`)

The `.claude/skills/` directory contains structured workflow guides used for LLM-assisted circuit interpretation and verification:
- `drasp-pipeline` — End-to-end orchestration from pruning to checkpoint stories.
- `drasp-prune`, `drasp-extract` — Pre-flight diagnostics, 3-stage pruning sweeps, and reading `EVIDENCE.md`.
- `drasp-assign-semantics`, `drasp-concepts`, `drasp-mlp-sae` — Looking up/binding frozen concepts, writing `semantics.py`, and labeling SAE MLP features.
- `drasp-to-python`, `drasp-checkpoint-diff`, `ppt-circuits` — Assembling verified `program.py` files and comparing circuits across checkpoints and pre-pretraining arms.

## Acknowledgments

The three-stage pruning design, mask sampler (Li & Janson, 2024), and D-RASP representation build directly on [lacoco-lab/decompiling_transformers](https://github.com/lacoco-lab/decompiling_transformers) (Huang et al., 2026, *Discovering Interpretable Algorithms by Decompiling Transformers to RASP*). Executable selector predicates follow Hayes et al. (2026, *Explaining Attention with Program Synthesis*). Minimal-pair benchmarks use SVA templates from Marks et al. (2025) and BLiMP (Warstadt et al., 2020).

The Olmicro implementation in `pdec/olmicro_hf.py` adapts the Apache-2.0 [allenai/olmicro](https://github.com/allenai/olmicro) Transformers plugin for multiple Transformers versions and exposes per-layer attention matrices. The mixing policies include ports of [ADO](https://github.com/yidingjiang/ado) and [EpiSelect](https://github.com/eysu35/EpiSelect).

## License

MIT License — see [`LICENSE`](LICENSE).
