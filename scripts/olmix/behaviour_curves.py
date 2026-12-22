import argparse
import json
import statistics as st
from pathlib import Path


def flat(rec):
    out = {f"loss_{d}": v for d, v in rec["domain_loss"].items()}
    out["induction_acc"] = rec["induction"]["acc"]
    out |= {f"{k}_acc": v["acc"] for k, v in rec["pairs"].items()}
    out["blimp"] = rec["blimp"]["overall"]
    out |= {f"blimp/{k}": v for k, v in rec["blimp"]["by_term"].items()}
    return out


def load(run):
    f = Path(run) / "behaviour.jsonl"
    if not f.exists():
        return {}
    return {(r := json.loads(line))["step"]: flat(r) for line in f.read_text().splitlines() if line.strip()}


def seed_mean(runs):
    steps = set.intersection(*(set(r) for r in runs)) if runs else set()
    out = {}
    for s in sorted(steps):
        out[s] = {}
        for m in runs[0][s]:
            vals = [r[s][m] for r in runs]
            out[s][m] = (st.mean(vals), (max(vals) - min(vals)) / 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--arms", default="natural,olmix")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--blimp", action="store_true")
    ap.add_argument("--metrics", default="induction_acc,sva_simple_acc,sva_nounpp_acc,sva_rc_acc,sva_within_rc_acc,blimp")
    a = ap.parse_args()
    arms, seeds, metrics = a.arms.split(","), a.seeds.split(","), a.metrics.split(",")
    for arch in ("olmo", "pythia"):
        curves = {arm: seed_mean([r for s in seeds if (r := load(Path(a.root, arch, arm, f"s{s}")))])
                  for arm in arms}
        steps = sorted(set.intersection(*(set(c) for c in curves.values())))
        if not steps:
            continue
        print(f"\n## {arch}: seed mean ± half-range ({', '.join(arms)})")
        print("| step | " + " | ".join(metrics) + " |")
        print("|---|" + "---|" * len(metrics))
        for s in steps:
            cells = [" / ".join(f"{curves[arm][s][m][0]:.3f}±{curves[arm][s][m][1]:.3f}" for arm in arms) for m in metrics]
            print(f"| {s} | " + " | ".join(cells) + " |")

        ref = curves[arms[0]]
        final = ref[steps[-1]]
        print(f"\n### {arch}: first step reaching x of {arms[0]}'s final value (chance-corrected: 0.5 for pairs)")
        print("| metric | x | " + " | ".join(arms) + " |")
        print("|---|---|" + "---|" * len(arms))
        for m in metrics:
            base = 0.0 if m == "induction_acc" else 0.5
            for x in (0.5, 0.8, 0.95):
                target = base + x * (final[m][0] - base)
                cells = [str(next((s for s in steps if curves[arm][s][m][0] >= target), "-")) for arm in arms]
                print(f"| {m} | {x} | " + " | ".join(cells) + " |")

        if a.blimp:
            terms = sorted(k for k in ref[steps[0]] if k.startswith("blimp/"))
            for s in [x for x in (2000, 5000, 10000, 50000) if x in steps]:
                d = sorted(((curves[arms[1]][s][t][0] - ref[s][t][0], t) for t in terms), reverse=True)
                print(f"\n{arch} step {s} BLiMP term diff ({arms[1]} - {arms[0]}): "
                      + ", ".join(f"{t[6:]} {v:+.3f}" for v, t in d))


if __name__ == "__main__":
    main()
