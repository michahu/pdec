import argparse
import itertools
import json
import os
from pathlib import Path


def expand_tasks(tasks):
    data = Path(os.environ.get("PDEC_DATA", Path(__file__).resolve().parent.parent / "data"))
    out = []
    for t in tasks:
        if t == "blimp_one_prefix" or t.startswith("blimp_term:"):
            idx = json.loads((data / "blimp" / "index.json").read_text())
            term = t.split(":", 1)[1] if ":" in t else None
            out += [f"blimp_{r['uid']}" for r in idx if r["one_prefix"] and term in (None, r["linguistics_term"])]
        else:
            out.append(t)
    return out


def resolve_model(m: str) -> str:
    if "/" in m:
        return m
    if m.startswith("olmicro-"):
        return f"allenai/{m if m.endswith('-base') else m + '-base'}"
    return f"EleutherAI/{m}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["prune", "diagnose", "extract"])
    ap.add_argument("--models", nargs="+", default=["pythia-160m"])
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--revisions", nargs="+", default=["step143000"])
    ap.add_argument("--coefs", nargs="+", default=["1e-4"])
    a = ap.parse_args()
    models = [resolve_model(m) for m in a.models]
    coefs = a.coefs if a.kind == "prune" else ["-"]
    for m, t, r, c in itertools.product(models, expand_tasks(a.tasks), a.revisions, coefs):
        print(a.kind, m, t, r, c)


if __name__ == "__main__":
    main()
