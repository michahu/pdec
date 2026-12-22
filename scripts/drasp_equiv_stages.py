import argparse
import glob
import json
import os
from pathlib import Path

ROLES = json.loads((Path(__file__).resolve().parents[1] / "configs/pythia_step143000.json").read_text())["roles"]
ROLE_HEADS = {size: [h for group in ROLES.values() for h in group[size]] for size in ROLES["controller"]}
TASKS = ["sva_all", "blimp_anaphor_number_agreement", "blimp_anaphor_gender_agreement",
         "blimp_regular_plural_subject_verb_agreement_1", "blimp_irregular_plural_subject_verb_agreement_1",
         "blimp_distractor_agreement_relational_noun", "blimp_determiner_noun_agreement_1",
         "blimp_determiner_noun_agreement_irregular_1", "blimp_determiner_noun_agreement_with_adjective_1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("PDEC_RUNS", "runs"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for size, heads in ROLE_HEADS.items():
        for t in TASKS:
            for run in sorted(glob.glob(f"{a.runs}/pythia-{size}/{t}/step143000/c*")):
                for st in (1, 2, 3):
                    p = Path(run) / f"stage{st}.json"
                    if not p.exists():
                        continue
                    d = json.loads(p.read_text())
                    cfg = d["config_pruned"]
                    rec = {"metrics": {k: d["metrics"].get(k) for k in ("pair_match", "num_edges", "num_params", "coef")}}
                    for hd in heads:
                        l, h = hd[1:].split("H")
                        c = cfg.get(l)
                        if c is None:
                            continue
                        rec[hd] = {"q": c["q"].get(h, []), "k": c["k"].get(h, []), "v": c["v"].get(h, []),
                                   "qk": c.get("qk", {}).get(h)}
                    rec["kept"] = [f"L{l}H{h}" for l in cfg if l != "lm_head" for h, v in cfg[l]["v"].items() if v]
                    out.setdefault(run, {})[f"stage{st}"] = rec
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print(len(out), "runs")


if __name__ == "__main__":
    main()
