import argparse
import json
from collections import defaultdict
from pathlib import Path

CONCEPTS = {"prev_token": ["sva", "anaphor", "blimp_sva"], "attend_clause_subject": ["sva", "blimp_sva"],
            "attend_latest_subject": ["sva", "anaphor"], "attend_main_subject": ["sva", "blimp_sva"],
            "attend_latest_person": ["person"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", required=True, help="concept_scan outputs <prefix>_<items>.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frac", type=float, default=0.01)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for concept, scans in CONCEPTS.items():
        score, n_heads, model = defaultdict(float), None, None
        for sc in scans:
            d = json.load(open(f"{a.prefix}_{sc}.json"))
            n_heads, model = d["n_layers"] * d["n_heads"], d["model"]
            for t in d["summary"].get(concept, {}).get("top", []):
                if t["consistent"]:
                    score[t["head"]] += t["worst_mass"] / len(scans)
        k = max(2, round(a.frac * n_heads))
        heads = sorted(score, key=score.get, reverse=True)[:k]
        if len(heads) < 2:
            print(f"{concept}: fewer than 2 consistent heads, skipped")
            continue
        (out / f"group_{concept}.py").write_text(
            "from pdec import concepts as C\n\nROWS = \"scored\"\n"
            f"SELECTORS = {{h: [C.{concept}, C.to_bos] for h in {tuple(heads)!r}}}\n")
        print(f"{model} {concept}: {heads}")


if __name__ == "__main__":
    main()
