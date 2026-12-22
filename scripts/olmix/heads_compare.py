import argparse
import itertools
from pathlib import Path

import numpy as np

SEEDS = (42, 43, 44)
METRICS = {"sva": ("imp_sva_simple", "imp_sva_nounpp", "imp_sva_rc", "imp_sva_within_rc"),
           "induction": ("nl_induction",), "prev": ("nl_prev",),
           **{f"loss_{d}": (f"imp_loss_{d}",) for d in ("arxiv", "c4", "open_web_math", "reddit", "stackexchange")}}


def load(root, arch, arm, s):
    z = np.load(Path(root, arch, arm, f"s{s}", "heads.npz"))
    steps = list(z["steps"])
    return steps, {m: sum(z[k] for k in ks) / len(ks) for m, ks in METRICS.items()}


def r(a, b):
    a, b = a.ravel(), b.ravel()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--show_steps", default="1000,2000,3000,5000,10000,20000,30000,40000,50000")
    a = ap.parse_args()
    show = [int(s) for s in a.show_steps.split(",")]
    for arch in ("olmo", "pythia"):
        runs = {(arm, s): load(a.root, arch, arm, s) for arm in ("natural", "olmix") for s in SEEDS}
        steps = runs[("natural", 42)][0]
        idx = {st: i for i, st in enumerate(steps)}
        show_ = [st for st in show if st in idx]
        last = idx[steps[-1]]
        print(f"\n## {arch}: head-map correlation, same seed across arms (r_arm) vs across seeds (r_seed)")
        print("| metric | " + " | ".join(f"{st}" for st in show_) + " | top-k at 50k |")
        print("|---|" + "---|" * len(show_) + "---|")
        for m in METRICS:
            cells = []
            for st in show_:
                i = idx[st]
                ra = np.nanmean([r(runs[("natural", s)][1][m][i], runs[("olmix", s)][1][m][i]) for s in SEEDS])
                rs = np.nanmean([r(runs[(arm, s1)][1][m][i], runs[(arm, s2)][1][m][i])
                                 for arm in ("natural", "olmix") for s1, s2 in itertools.combinations(SEEDS, 2)])
                cells.append(f"{ra:.2f} ({rs:+.2f})")
            ov = []
            for s in SEEDS:
                top = [set(np.argsort(runs[(arm, s)][1][m][last].ravel())[-a.k:]) for arm in ("natural", "olmix")]
                ov.append(len(top[0] & top[1]))
            print(f"| {m} | " + " | ".join(cells) + f" | {'/'.join(map(str, ov))} of {a.k} |")

        print(f"\n### {arch}: stability within a run, r(map at step, map at 50k), mean over the 6 runs")
        print("| metric | " + " | ".join(f"{st}" for st in show_) + " |")
        print("|---|" + "---|" * len(show_))
        for m in METRICS:
            cells = [np.nanmean([r(x[1][m][idx[st]], x[1][m][last]) for x in runs.values()]) for st in show_]
            print(f"| {m} | " + " | ".join(f"{c:.2f}" for c in cells) + " |")

        print(f"\n### {arch}: onset of ERM's 50k top-{a.k} heads (median step reaching half the head's 50k value)")
        print("| metric | ERM | OLMix | heads (seed 42, L.H) |")
        print("|---|---|---|---|")
        for m in METRICS:
            on = {"natural": [], "olmix": []}
            for s in SEEDS:
                ref = runs[("natural", s)][1][m]
                L, H = ref.shape[1:]
                top = np.argsort(ref[last].ravel())[-a.k:]
                for arm in on:
                    x = runs[(arm, s)][1][m].reshape(len(steps), -1)
                    for h in top:
                        target = 0.5 * ref[last].ravel()[h]
                        on[arm].append(next((steps[i] for i in range(len(steps)) if x[i, h] >= target), np.inf))
                if s == 42:
                    names = " ".join(f"{h // H}.{h % H}" for h in top[::-1])
            print(f"| {m} | {np.median(on['natural']):.0f} | {np.median(on['olmix']):.0f} | {names} |")


if __name__ == "__main__":
    main()
