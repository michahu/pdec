import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from concept_curves import ARCHS, ARMS, DEFAULT_GROUP, GROUPS, SEEDS, group_stats

K = 3


def candidates(path, concept, items):
    top = json.loads(Path(path).read_text())["summary"][concept]["top"]
    cons = [(h["head"], m) for h in top for ok, m in [group_stats(h, items)] if ok]
    return [h for h, _ in sorted(cons, key=lambda x: -x[1])[:K]], dict(cons)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="runs_olmix/concepts")
    ap.add_argument("--out", default="runs_olmix/bind")
    ap.add_argument("--concept", default="attend_clause_subject")
    a = ap.parse_args()
    items = GROUPS.get(a.concept, DEFAULT_GROUP)
    for run in (f"{arch}_{arm}_s{s}" for arch in ARCHS for arm in ARMS for s in SEEDS):
        d = Path(a.scan, run)
        final, _ = candidates(d / "step50000.json", a.concept, items)
        for f in sorted(d.glob("step*.json")):
            st = int(re.fullmatch(r"step(\d+)\.json", f.name).group(1))
            here, _ = candidates(f, a.concept, items)
            heads = list(dict.fromkeys(here + final))
            lines = ["from pdec import concepts as C", "", 'ROWS = "scored"', "SELECTORS = {"]
            lines += [f'    "{h}": [C.{a.concept}, C.to_bos],' for h in heads]
            lines += ["}", ""]
            o = Path(a.out, run, f"step{st}.py")
            o.parent.mkdir(parents=True, exist_ok=True)
            o.write_text("\n".join(lines))
        print(run, "50k heads:", ", ".join(final))


if __name__ == "__main__":
    main()
