import argparse
import glob
import json
import os
import re
from collections import defaultdict
from pathlib import Path

MODELS = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b", "pythia-1.4b"]
CONCEPTS = ["prev_token", "attend_clause_subject", "attend_latest_subject", "attend_main_subject", "attend_latest_person"]
GROUPS = {"SVA templates": ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc"],
          "BLiMP SVA": ["blimp_regular_plural_subject_verb_agreement_1", "blimp_irregular_plural_subject_verb_agreement_1",
                        "blimp_distractor_agreement_relational_noun"],
          "anaphor": ["blimp_anaphor_number_agreement", "blimp_anaphor_gender_agreement"]}
SHORT = {"sva_simple": "simple", "sva_nounpp": "nounpp", "sva_rc": "rc", "sva_within_rc": "within_rc",
         "blimp_regular_plural_subject_verb_agreement_1": "regular", "blimp_irregular_plural_subject_verb_agreement_1": "irregular",
         "blimp_distractor_agreement_relational_noun": "distractor", "blimp_anaphor_number_agreement": "number",
         "blimp_anaphor_gender_agreement": "gender"}
BAR, VACUOUS = 0.02, 0.03


def load(runs_root, models):
    rows = defaultdict(dict)
    for m in models:
        for f in glob.glob(f"{runs_root}/{m}/_full_model/semantics/consistency_group_*.json"):
            c = re.match(r".*consistency_group_(.+?)_(sva_|blimp_)", f).group(1)
            for t, x in json.load(open(f))["group"]["full"]["items"].items():
                rows[(c, m)][t] = x
    return rows


def cell(rows, items):
    if any(t not in rows for t in items):
        return "–"
    xs = {t: rows[t] for t in items}
    ok = {t: x["cost"] <= BAR and x["heads_w_pos"] == x["n_heads"] for t, x in xs.items()}
    ko = max(x["ko_ld_cost"] for x in xs.values())
    n = next(iter(xs.values()))["n_heads"]
    if all(ok.values()):
        return f"**holds** ({n}h, ko {ko:.2f})" + ("" if ko >= VACUOUS else " vacuous")
    bad = [f"{SHORT[t]} " + ("w0 " if x["heads_w_pos"] < x["n_heads"] else "") + f"c{x['cost']:.3f}"
           for t, x in xs.items() if not ok[t]]
    return f"fails ({n}h, ko {ko:.2f}; {', '.join(bad)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("PDEC_RUNS", "runs"))
    ap.add_argument("--models", default=",".join(MODELS), help="comma-separated model directory names")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    rows = load(a.runs, models)
    lines = ["Group binding verdicts (full model): cell = holds / fails with group size (h) and the largest joint-knockout "
             "cost on the logit difference (ko)."]
    for c in CONCEPTS:
        lines += ["", f"### {c}", "", "| phenomenon | " + " | ".join(m.replace("pythia-", "") for m in models) + " |",
                  "|---|" + "---|" * len(models)]
        lines += [f"| {g} | " + " | ".join(cell(rows[(c, m)], items) for m in models) + " |" for g, items in GROUPS.items()]
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
