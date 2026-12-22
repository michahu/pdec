import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from consistency import graph_heads


def short(t):
    return t.replace("blimp_", "").replace("sva_", "").replace("_agreement", "").replace("_subject_verb", "_sva")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="consistency.py JSON output files")
    args = ap.parse_args()
    rows, items = [], []
    for f in args.files:
        r = json.load(open(f))
        model = (r.get("model") or json.load(open(r["run"] + "/args.json"))["model"]).split("/")[-1]
        kept = graph_heads(r["run"]) if r.get("run") else set()
        for hd, v in r["verdicts"].items():
            for g, x in v.items():
                c = next(iter(x["items"].values()))["concept"]
                w = "w_model" if g == "full" else "w_graph"
                cells = {t: f"{y[w]:g} / {y['cost']:+.3f} / {y['ko_cost']:+.3f}" for t, y in x["items"].items()}
                items += [t for t in cells if t not in items]
                holds = x.get("holds") if g == "full" or hd in kept else None
                verdict = {True: "**holds**", False: "fails", None: "n/a (not in graph)"}[holds]
                rows.append((model, hd, c, "full model" if g == "full" else r["results"][g][next(iter(cells))]["graph"],
                             verdict, cells))
    print("| model | head | concept | graph | verdict | " + " | ".join(short(t) for t in items) + " |")
    print("|---" * (5 + len(items)) + "|")
    for model, hd, c, g, verdict, cells in rows:
        print(f"| {model} | {hd} | {c} | {g} | {verdict} | " + " | ".join(cells.get(t, "") for t in items) + " |")


if __name__ == "__main__":
    main()
