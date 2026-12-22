import argparse
import glob
import json
import math
import os
from pathlib import Path

ARMS = ["c4_only", "shuff_dyck500_c4", "rand500_c4", "r_sd500_mlp", "r_sd500_blocks"]
OLMICRO_ARMS = [
    "c4_only",
    "shuff_dyck500_c4",
    "rand500_c4",
    "r_sd500_blocks",
    "r_sd500_mlp",
    "r_sd500_deltanet",
    "r_sd500_attn",
]
SEEDS = ["s0", "s1", "s2", "s3407"]
STEPS = [0, 250, 500, 1000, 2000, 10000]
TEMPLATES = ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc"]


def _safe_min(vals):
    clean = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return min(clean) if len(clean) == len(vals) and clean else float("nan")


def _max_valid(grid, layer_indices=None):
    vals = []
    for l, row in enumerate(grid):
        if layer_indices is not None and l not in layer_indices:
            continue
        for v in row:
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                vals.append(v)
    return max(vals) if vals else float("nan")


def worst_template_mass(path):
    with open(path) as fh:
        d = json.load(fh)
    m = [d["subsets"][t]["concepts"]["attend_clause_subject"]["mass"] for t in TEMPLATES]
    grid = [[_safe_min([x[l][h] for x in m]) for h in range(len(m[0][l]))] for l in range(len(m[0]))]
    return grid, d.get("layer_types")


def _find_trainer_state(run_dir: Path) -> Path | None:
    direct = run_dir / "trainer_state.json"
    if direct.exists():
        return direct
    cks = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    for ck in reversed(cks):
        ts = ck / "trainer_state.json"
        if ts.exists():
            return ts
    return None


def _discover_subject_head(root: str, recipe: str, arm: str, seed: str, step: int = 1000) -> str | None:
    cands = glob.glob(f"{root}/decomp_{recipe}_{seed}/{arm}/sva_all/step{step}/*/semantics/circuit.json")
    if not cands:
        return None
    if len(cands) != 1:
        raise ValueError(f"Multiple circuits for {arm}/{seed}: {cands}")
    d = json.loads(Path(cands[0]).read_text())
    subs = d.get("subject", [])
    if not subs:
        return None
    gm = d.get("graph_mass", {})
    return max(subs, key=lambda h: gm.get(h, {}).get("clause_subj", 0.0))


def collect_mass_loss(
    root: str,
    recipe: str = "release",
    arms: list[str] | None = None,
    seeds: list[str] | None = None,
    steps: list[int] | None = None,
    auto_subject_head: bool = True,
) -> dict:
    use_arms = arms or ARMS
    use_seeds = seeds or SEEDS
    use_steps = steps or STEPS
    out = {}
    for a in use_arms:
        for s in use_seeds:
            k = f"{a}/{s}"
            scans = [f"{root}/concept_scan/{recipe}/{a}/{s}/step{st}.json" for st in use_steps]
            if not all(os.path.exists(p) for p in scans):
                print("skip", k, "(concept scans missing)")
                continue
            parsed = [worst_template_mass(p) for p in scans]
            worst = [w for w, _ in parsed]
            ltypes = parsed[0][1]
            rec = {"best": [round(_max_valid(w), 4) for w in worst]}
            if ltypes and set(ltypes) > {"full_attention"}:
                rec["layer_types"] = ltypes
                full_idx = {i for i, lt in enumerate(ltypes) if lt == "full_attention"}
                lin_idx = {i for i, lt in enumerate(ltypes) if lt == "linear_attention"}
                rec["best_full_attn"] = [round(_max_valid(w, full_idx), 4) for w in worst]
                rec["best_deltanet"] = [round(_max_valid(w, lin_idx), 4) for w in worst]
            sub_head = _discover_subject_head(root, recipe, a, s) if auto_subject_head else None
            if sub_head:
                L, H = (int(x) for x in sub_head[1:].split("H"))
                if L < len(worst[0]) and H < len(worst[0][L]):
                    rec["prog"] = [round(w[L][H], 4) for w in worst]
                    rec["prog_head"] = sub_head
            run_dir = Path(root) / "runs" / recipe / a / s
            ev = {}
            eval_path = run_dir / "evals.jsonl"
            if eval_path.exists():
                with open(eval_path) as fh:
                    for line in fh:
                        if line.strip():
                            e = json.loads(line)
                            ev[e["step"]] = round(e["c4_loss"], 4)
            rec["eval"] = ev
            ts_path = _find_trainer_state(run_dir)
            if ts_path is not None:
                hist = json.loads(ts_path.read_text())["log_history"]
                hist = [x for x in hist if "loss" in x]
                rec["train"] = [
                    [
                        hist[i]["step"],
                        round(sum(x["loss"] for x in hist[max(0, i - 5):i + 5]) / len(hist[max(0, i - 5):i + 5]), 4),
                    ]
                    for i in range(0, len(hist), 10)
                ]
            else:
                rec["train"] = []
            out[k] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppt-root", default=os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"))
    ap.add_argument("--recipe", default="release")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", default=None)
    ap.add_argument("--steps", nargs="+", type=int, default=None)
    ap.add_argument("--auto-subject-head", action=argparse.BooleanOptionalAction, default=True, help="read subject head from circuit.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = collect_mass_loss(
        args.ppt_root,
        recipe=args.recipe,
        arms=args.arms,
        seeds=args.seeds,
        steps=args.steps,
        auto_subject_head=args.auto_subject_head,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh)
    print("wrote", len(out), "runs to", args.out)


if __name__ == "__main__":
    main()
