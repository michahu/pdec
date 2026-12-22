import argparse
import glob
import json
from collections import defaultdict
from pathlib import Path

GROUPS = {
    "SVA templates": ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc"],
    "BLiMP SVA": ["blimp_regular_plural_subject_verb_agreement_1", "blimp_irregular_plural_subject_verb_agreement_1",
                  "blimp_distractor_agreement_relational_noun"],
    "anaphor": ["blimp_anaphor_number_agreement", "blimp_anaphor_gender_agreement"],
    "det-noun": ["blimp_determiner_noun_agreement_1", "blimp_determiner_noun_agreement_irregular_1",
                 "blimp_determiner_noun_agreement_with_adjective_1"],
}
SIZES = ["pythia-160m", "pythia-410m", "pythia-1b"]
BAR = 0.02
VACUOUS = 0.03


def short(t):
    return (t.replace("blimp_", "").replace("sva_", "").replace("_agreement", "").replace("_subject_verb", "_sva")
            .replace("determiner_noun", "det_noun"))


def load(roots, graph):
    out = defaultdict(dict)
    for root in roots:
        for f in glob.glob(f"{root}/**/consistency*.json", recursive=True):
            try:
                r = json.load(open(f))
            except (json.JSONDecodeError, OSError):
                continue
            if "verdicts" not in r:
                continue
            model = (r.get("model") or json.load(open(Path(r["run"]) / "args.json"))["model"]).split("/")[-1]
            for hd, v in r["verdicts"].items():
                if graph not in v:
                    continue
                for t, y in v[graph]["items"].items():
                    w = y["w_model"] if graph == "full" else y["w_graph"]
                    out[(model, y["concept"], hd)][t] = dict(y, w=w, ok=w > 0 and y["cost"] <= BAR, src=f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--sizes", default=None, help="comma-separated model sizes (default: pythia-160m,pythia-410m,pythia-1b)")
    ap.add_argument("--graph", default="full", choices=["full", "run"])
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    sizes = a.sizes.split(",") if a.sizes else SIZES
    res = load(a.roots, a.graph)
    concepts = sorted({c for _, c, _ in res})
    lines = [f"Binding verdicts ({'full model' if a.graph == 'full' else 'decompiled graph'}); cell = heads holding on "
             f"every item of the group [max knockout cost: pair_match / logit diff; 'vacuous' if the logit-diff knockout is < 0.03 everywhere], else best head with its worst item (cost / ko).", ""]
    for c in concepts:
        hdr = [s.replace("pythia-", "").replace("olmicro-", "").replace("-base", "") for s in sizes]
        lines += [f"### {c}", "", "| phenomenon | " + " | ".join(hdr) + " |",
                  "|---|" + "---|" * len(sizes)]
        for g, items in GROUPS.items():
            cells = []
            for s in sizes:
                heads = {hd: rows for (m, cc, hd), rows in res.items() if m == s and cc == c}
                cover = {hd: rows for hd, rows in heads.items() if all(t in rows for t in items)}
                if not cover:
                    cells.append("–")
                    continue
                hold = []
                for hd, rows in cover.items():
                    if all(rows[t]["ok"] for t in items):
                        ko = max(rows[t]["ko_cost"] for t in items)
                        ko_ld = max(rows[t].get("ko_ld_cost", 0.0) for t in items)
                        hold.append((ko_ld < VACUOUS, f"{hd} [ko {ko:.2f}/{ko_ld:.2f}]" + (" (vacuous)" if ko_ld < VACUOUS else "")))
                hold = [h for _, h in sorted(hold)]
                if hold:
                    cells.append("**holds**: " + ", ".join(hold))
                    continue
                def badness(rows):
                    return sum(not rows[t]["ok"] for t in items), max(rows[t]["cost"] for t in items)
                hd, rows = min(cover.items(), key=lambda kv: badness(kv[1]))
                bad = [t for t in items if not rows[t]["ok"]]
                worst = max(bad, key=lambda t: (rows[t]["w"] == 0, rows[t]["cost"]))
                y = rows[worst]
                why = "w 0" if y["w"] == 0 else f"cost {y['cost']:.3f}"
                cells.append(f"fails: {hd} ({len(bad)}/{len(items)} items; {short(worst)}: {why} / ko {y['ko_cost']:.3f})")
            lines.append(f"| {g} | " + " | ".join(cells) + " |")
        lines.append("")
    text = "\n".join(lines)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
