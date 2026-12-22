import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

STEPS = [0, 250, 500, 1000, 2000, 10000]
OTHER_ARMS = [
    "shuff_dyck500_c4",
    "rand500_c4",
    "r_sd500_mlp",
    "r_sd500_blocks",
    "r_sd500_deltanet",
    "r_sd500_attn",
]


def corr(x, y):
    r, p = stats.pearsonr(x, y)
    rs, ps = stats.spearmanr(x, y)
    return [round(float(r), 2), float(f"{p:.2g}"), round(float(rs), 2), float(f"{ps:.2g}")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--metric", default="best", choices=["best", "prog", "best_full_attn", "best_deltanet"])
    ap.add_argument("--seeds", nargs="+", default=["s0", "s1", "s2"])
    ap.add_argument("--steps", nargs="+", type=int, default=STEPS)
    ap.add_argument("--other-arms", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    D = json.load(open(a.data))
    steps = a.steps
    other_arms = set(a.other_arms) if a.other_arms else (set(OTHER_ARMS) | {k.split("/")[0] for k in D} - {"c4_only"})
    runs = [k for k in D if a.metric in D[k] and k.split("/")[1] in a.seeds]
    ev = lambda k, i: D[k]["eval"][str(steps[i])] if str(steps[i]) in D[k]["eval"] else D[k]["eval"][steps[i]]
    res = {"per": {}, "runs": runs}
    xs, ys, xr, yr = [], [], [], []
    for i in range(1, len(steps)):
        m = np.array([D[k][a.metric][i] for k in runs])
        loss = np.array([ev(k, i) for k in runs])
        res["per"][steps[i]] = corr(m, loss) + [len(runs)]
        xs += list(m); ys += list(loss); xr += list(m - m.mean()); yr += list(loss - loss.mean())
    res["pooled"] = corr(xs, ys) + [len(xs)]
    res["demeaned"] = corr(xr, yr) + [len(xr)]
    n_s = len(steps)
    mid = min(4, n_s)
    windows = [(1, n_s, f"{steps[1]}-{steps[-1]}")]
    if mid > 1 and mid < n_s:
        windows.extend([(1, mid, f"{steps[1]}-{steps[mid - 1]}"), (mid, n_s, f"{steps[mid]}-{steps[-1]}")])
    for lo, hi, lab in windows:
        dx, dy = [], []
        for k in runs:
            arm, s = k.split("/")
            base = f"c4_only/{s}"
            if arm not in other_arms or base not in runs:
                continue
            for i in range(lo, hi):
                dx.append(D[k][a.metric][i] - D[base][a.metric][i])
                dy.append(ev(k, i) - ev(base, i))
        if len(dx) >= 2:
            res[f"paired_{lab}"] = corr(dx, dy) + [len(dx)]
    print(json.dumps({k: v for k, v in res.items() if k != "runs"}, indent=1))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
