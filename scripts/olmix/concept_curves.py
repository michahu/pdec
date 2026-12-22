import argparse
import json
import re
from pathlib import Path

import numpy as np

ARCHS, ARMS, SEEDS = ("olmo", "pythia"), ("natural", "olmix"), (42, 43, 44)
SVA7 = ("sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc", "blimp_distractor_agreement_relational_noun",
        "blimp_irregular_plural_subject_verb_agreement_1", "blimp_regular_plural_subject_verb_agreement_1")
AGR9 = SVA7 + ("blimp_anaphor_gender_agreement", "blimp_anaphor_number_agreement")
GROUPS = {"attend_clause_subject": SVA7}
DEFAULT_GROUP = AGR9


def group_stats(head, items):
    sub = {k: v for k, v in head["per_subset"].items() if k.split("|")[0] in items}
    if not sub:
        return False, 0.0
    return all(v["w"] > 0 for v in sub.values()), min(v["mass"] for v in sub.values())


def run_curves(d):
    out = {}
    for f in Path(d).glob("step*.json"):
        st = int(re.fullmatch(r"step(\d+)\.json", f.name).group(1))
        s = json.loads(f.read_text())["summary"]
        for c, v in s.items():
            items = GROUPS.get(c, DEFAULT_GROUP)
            stats = [(h["head"],) + group_stats(h, items) for h in v["top"]]
            cons = [(name, m) for name, ok, m in stats if ok]
            best = max(cons, key=lambda x: x[1]) if cons else (None, 0.0)
            out.setdefault(c, {})[st] = {"best": best[1], "head": best[0], "n": len(cons),
                                         "n_scanned": len(stats)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/concepts")
    ap.add_argument("--json", default=None, help="also write the per-run curves here")
    a = ap.parse_args()
    allc = {f"{arch}_{arm}_s{s}": run_curves(Path(a.root, f"{arch}_{arm}_s{s}"))
            for arch in ARCHS for arm in ARMS for s in SEEDS}
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(allc, indent=1))
    for arch in ARCHS:
        concepts = list(allc[f"{arch}_natural_s42"])
        steps = sorted(allc[f"{arch}_natural_s42"][concepts[0]])
        print(f"\n## {arch}: best consistent head's worst-item mass, seed mean (ERM / OLMix); [n consistent heads]")
        print("| concept | " + " | ".join(map(str, steps)) + " |")
        print("|---|" + "---|" * len(steps))
        mean = {}
        for c in concepts:
            for arm in ARMS:
                mean[(c, arm)] = np.array([[allc[f"{arch}_{arm}_s{s}"][c][st]["best"] for st in steps] for s in SEEDS]).mean(0)
            ns = {arm: np.array([[allc[f"{arch}_{arm}_s{s}"][c][st]["n"] for st in steps] for s in SEEDS]).mean(0)
                  for arm in ARMS}
            cells = [f"{mean[(c, 'natural')][i]:.2f} / {mean[(c, 'olmix')][i]:.2f} [{ns['natural'][i]:.0f}/{ns['olmix'][i]:.0f}]"
                     for i in range(len(steps))]
            print(f"| {c} | " + " | ".join(cells) + " |")
        print(f"\n### {arch}: first step the seed mean reaches x of ERM's 50k value")
        print("| concept | x | ERM | OLMix |")
        print("|---|---|---|---|")
        for c in concepts:
            final = mean[(c, "natural")][-1]
            for x in (0.5, 0.8):
                cells = [next((str(steps[i]) for i in range(len(steps)) if mean[(c, arm)][i] >= x * final), "-")
                         for arm in ARMS]
                print(f"| {c} | {x} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
