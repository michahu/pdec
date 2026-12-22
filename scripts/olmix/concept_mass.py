import argparse
import json
import re
from pathlib import Path

ITEMS = ("sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc", "blimp_distractor_agreement_relational_noun",
         "blimp_irregular_plural_subject_verb_agreement_1", "blimp_regular_plural_subject_verb_agreement_1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="runs_olmix/concepts")
    ap.add_argument("--concept", default="attend_clause_subject")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    for d in sorted(p for p in Path(a.scan).iterdir() if p.is_dir()):
        for f in d.glob("step*.json"):
            st = int(re.fullmatch(r"step(\d+)\.json", f.name).group(1))
            top = json.loads(f.read_text())["summary"][a.concept]["top"]
            out.setdefault(d.name, {})[st] = {h["head"]: {k: round(h["per_subset"][k]["mass"], 4) for k in ITEMS
                                                          if k in h["per_subset"]} for h in top}
    p = Path(a.out or f"runs_olmix/concept_mass_{a.concept}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out))
    print("wrote", p, {r: len(v) for r, v in out.items()})


if __name__ == "__main__":
    main()
