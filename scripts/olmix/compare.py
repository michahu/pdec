import argparse
import json
import math
from pathlib import Path

DOMAINS = ["arxiv", "c4", "open_web_math", "reddit", "stackexchange"]


def curve(run_dir, offset):
    run_dir = Path(run_dir)
    f = run_dir / "trainer_state.json"
    if not f.exists():
        cks = sorted(run_dir.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
        if not cks:
            return {}
        f = cks[-1]
    out = {}
    for x in json.loads(f.read_text())["log_history"]:
        for d in DOMAINS:
            if f"eval_{d}_loss" in x:
                out.setdefault(x["step"] + offset, {})[d] = x[f"eval_{d}_loss"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--steps", default="10000,20000,30000,40000,50000")
    ap.add_argument("--seeds", default="42,43,44")
    a = ap.parse_args()
    steps = [int(s) for s in a.steps.split(",")]
    seeds = a.seeds.split(",")
    for arch in ("olmo", "pythia"):
        arms = {arm: (Path(a.root, arch, arm, "s{s}"), 10000 if arm in ("opm", "ctrl") else 0)
                for arm in ("natural", "olmix", "prefix", "ctrl", "opm")}
        print(f"\n## {arch}: mean ppl over the 5 domains (exp of each domain loss, averaged), per seed")
        print("| arm | " + " | ".join(f"step {s}" for s in steps) + " |")
        print("|---|" + "---|" * len(steps))
        for arm, (pat, off) in arms.items():
            cells = []
            for st in steps:
                vals = []
                for s in seeds:
                    c = curve(str(pat).format(s=s), off).get(st)
                    if c and len(c) == 5:
                        vals.append(sum(math.exp(v) for v in c.values()) / 5)
                cells.append(", ".join(f"{v:.2f}" for v in vals) if vals else "")
            if any(cells):
                print(f"| {arm} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
