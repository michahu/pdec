import argparse
import glob
import json
import os
from pathlib import Path

TASKS = ["sva_nounpp", "sva_rc"]
ARMS = ["c4_only", "shuff_dyck500_c4", "rand500_c4", "r_sd500_mlp", "r_sd500_blocks"]
SEEDS = ["s0", "s1", "s2", "s3407"]


def discover_heads(consistency_json: Path, ko_keys: set[str] | None = None) -> tuple[list[str], str | None]:
    cj = consistency_json.parent / "circuit.json"
    if not cj.exists():
        return [], None
    d = json.loads(cj.read_text())
    sal = [h for h in d.get("salience", []) if ko_keys is None or h in ko_keys]
    subs = [h for h in d.get("subject", []) if ko_keys is None or h in ko_keys]
    if not subs:
        return sal, None
    gm = d.get("graph_mass", {})
    sub = max(subs, key=lambda h: gm.get(h, {}).get("clause_subj", 0.0))
    return sal, sub


def compute_knockouts(
    ppt_root: str,
    recipe: str = "release",
    step: int = 1000,
    arms: list[str] | None = None,
    seeds: list[str] | None = None,
    auto_heads: bool = False,
    heads_map: dict | None = None,
) -> dict:
    out = {}
    use_arms = sorted(arms) if arms is not None else sorted(ARMS)
    use_seeds = list(seeds) if seeds is not None else list(SEEDS)
    for arm in use_arms:
        for s in use_seeds:
            k = f"{arm}/{s}"
            fs = sorted(glob.glob(f"{ppt_root}/decomp_{recipe}_{s}/{arm}/sva_all/step{step}/*/semantics/consistency_circuit.json"))
            if not fs:
                print("skip", k, "(no consistency_circuit.json)")
                continue
            if len(fs) != 1:
                raise ValueError(f"Multiple knockout runs for {k}: {fs}")
            cf = Path(fs[0])
            doc = json.loads(cf.read_text())
            ko = {t: doc["results"]["full"][t]["knockout"] for t in TASKS}
            base = {
                t: doc["results"]["full"][t].get("semantics", {}).get("graph_without_surrogates", {}).get("pair_match", 1.0)
                for t in TASKS
            }
            available = set.intersection(*(set(values) for values in ko.values()))
            if not auto_heads and heads_map is not None and k in heads_map:
                sal, sub = heads_map[k]
                sal = [h for h in sal if h in available]
            else:
                sal, sub = discover_heads(cf, available)
            if sub is None or sub not in available:
                print("skip", k, "(could not resolve subject head)")
                continue

            def cost(h):
                return round(max(base[t] - ko[t][h]["pair_match"] for t in TASKS), 3)

            out[k] = [max(cost(h) for h in sal) if sal else None, cost(sub), cost("all")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppt-root", default=os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"))
    ap.add_argument("--recipe", default="release")
    ap.add_argument("--step", type=int, default=1000)
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", default=None)
    ap.add_argument("--auto-heads", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = compute_knockouts(
        args.ppt_root,
        recipe=args.recipe,
        step=args.step,
        arms=args.arms,
        seeds=args.seeds,
        auto_heads=args.auto_heads,
    )
    for k, v in out.items():
        print(k, v)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
