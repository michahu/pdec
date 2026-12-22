import argparse
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parents[2] / "docs" / "tmlr"
ARMS = ["c4_only", "shuff_dyck500_c4", "rand500_c4", "r_sd500_mlp", "r_sd500_blocks"]
STEPS = [0, 250, 500, 1000, 2000, 10000]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--seeds", nargs="+", default=["s0", "s1", "s2"])
    args = ap.parse_args()
    data_dir, S = args.data, args.seeds
    D = json.loads((data_dir / "ppt_mass_loss.json").read_text())
    F = json.loads((data_dir / "figdata.json").read_text())
    F["ppt_seed"] = {k: {"best": v["best"], "prog": v.get("prog"), "eval": [v["eval"][str(s)] for s in STEPS]}
                     for k, v in sorted(D.items())}
    F["ppt_ko"] = json.loads((data_dir / "ppt_knockouts.json").read_text())
    F["ppt_corr"] = json.loads((data_dir / "ppt_corr.json").read_text())
    F["ppt_best"] = {a: [round(float(x), 2) for x in np.mean([D[f"{a}/{s}"]["best"] for s in S], 0)] for a in ARMS}
    F["ppt_train"] = {}
    for a in ARMS:
        cur = [dict(D[f"{a}/{s}"]["train"]) for s in S]
        steps = sorted(set.intersection(*[set(c) for c in cur]))
        F["ppt_train"][a] = [[st, round(float(np.mean([c[st] for c in cur])), 3)] for st in steps if st >= 50]
    F["ppt_dtrain"] = {}
    for a in ARMS[1:]:
        per = []
        for s in S:
            c, p = dict(D[f"c4_only/{s}"]["train"]), dict(D[f"{a}/{s}"]["train"])
            st = sorted(set(c) & set(p))
            d = np.convolve(np.array([p[x] - c[x] for x in st]), np.ones(5) / 5, mode="same")
            per.append(dict(zip(st, d)))
        st = sorted(set.intersection(*[set(x) for x in per]))
        F["ppt_dtrain"][a] = [[x, round(float(np.mean([q[x] for q in per])), 4), round(float(min(q[x] for q in per)), 4),
                               round(float(max(q[x] for q in per)), 4)] for x in st if 250 <= x <= 9800]
    F["ppt_seeds"] = S
    (data_dir / "figdata.json").write_text(json.dumps(F))
    print("figdata: PPT on", S, "| per-seed runs", len(F["ppt_seed"]), "| knockouts", len(F["ppt_ko"]))


if __name__ == "__main__":
    main()
