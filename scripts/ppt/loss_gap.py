import json
import re
import sys
from pathlib import Path

WINDOWS = [(5, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 3000), (3000, 4000), (4000, 6000),
           (6000, 8000), (8000, 9000), (9000, 10001)]


def trainer_loss(run):
    p = Path(run)
    direct = p / "trainer_state.json"
    if direct.exists():
        hist = json.loads(direct.read_text())["log_history"]
    else:
        ck = max(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
        hist = json.loads((ck / "trainer_state.json").read_text())["log_history"]
    return {h["step"]: h["loss"] for h in hist if "loss" in h}


def gaps(base, treat):
    steps = sorted(set(base) & set(treat))
    out = []
    for a, b in WINDOWS:
        ss = [s for s in steps if a <= s < b]
        out.append((sum(base[s] for s in ss) / len(ss), sum(treat[s] - base[s] for s in ss) / len(ss)) if ss else None)
    return out


def main(argv):
    runs = dict(a.split("=", 1) for a in argv if "=" in a)
    pairs = {}
    for k, v in runs.items():
        m = re.fullmatch(r"(base|treat)(\w*)", k)
        assert m, k
        pairs.setdefault(m.group(2), {})[m.group(1)] = trainer_loss(v)
    cols = {(k.lstrip("_") or "run"): gaps(p["base"], p["treat"]) for k, p in sorted(pairs.items())}
    print("steps        " + "".join(f"{c:>18s}" for c in cols) + "      mean gap")
    for i, (a, b) in enumerate(WINDOWS):
        row = [c[i] for c in cols.values()]
        cells = "".join(f"   {r[0]:6.3f} {r[1]:+.4f}" if r else " " * 18 for r in row)
        ours = [r[1] for r in row if r]
        print(f"{a:5d}-{b:5d}  {cells}   {sum(ours) / len(ours):+.4f}" if ours else f"{a:5d}-{b:5d}  {cells}")


if __name__ == "__main__":
    main(sys.argv[1:])
