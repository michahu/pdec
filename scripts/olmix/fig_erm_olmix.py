import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TEXTWIDTH = 6.5
ARMS = [("natural", "ERM (uniform)", "#e8692c"), ("olmix", "OLMix", "#2a6fd1")]
ARCHS = [("olmo", "OLMo, 150M"), ("pythia", "Pythia-160m architecture")]
SEEDS = (42, 43, 44)
SVA = ("sva_nounpp", "sva_rc", "sva_within_rc")
METRICS = [("SVA", "-", lambda r: np.mean([r["pairs"][k]["acc"] for k in SVA])),
           ("BLiMP", "--", lambda r: r["blimp"]["overall"])]


def curves(root, arch, arm, fn):
    runs = []
    for s in SEEDS:
        rows = [json.loads(l) for l in Path(root, arch, arm, f"s{s}", "behaviour.jsonl").read_text().splitlines() if l]
        runs.append({r["step"]: fn(r) for r in rows})
    steps = sorted(set.intersection(*(set(r) for r in runs)) - {0})
    y = np.array([[r[s] for s in steps] for r in runs])
    return np.array(steps), y.mean(0), y.min(0), y.max(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--out", default="figures/olmix_behaviour")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
    for ax, (arch, title) in zip(axes, ARCHS):
        ax.axhline(0.5, color="0.75", lw=0.6, zorder=0)
        ax.text(4.5e4, 0.505, "chance", fontsize=6.5, color="0.45", va="bottom", ha="right")
        for metric, ls, fn in METRICS:
            for arm, label, col in ARMS:
                x, m, lo, hi = curves(a.root, arch, arm, fn)
                ax.fill_between(x, lo, hi, color=col, alpha=0.15, lw=0)
                ax.plot(x, m, color=col, ls=ls)
            ax.text(5.2e4, m[-1], f" {metric}", fontsize=7, color="0.2", va="center")
        ax.set_xscale("log")
        ax.set_xlim(250, 5e4)
        ax.set_ylim(0.45, 1.02)
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.grid(axis="y", color="0.92", lw=0.5)
    axes[0].set_ylabel("accuracy (seed mean, range shaded)")
    handles = [Line2D([], [], color=c, label=l) for _, l, c in ARMS] + \
              [Line2D([], [], color="0.3", ls=ls, label=m + (" (nounpp, rc, within-rc)" if m == "SVA" else ""))
               for m, ls, _ in METRICS]
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=4, handlelength=1.8,
               bbox_to_anchor=(0.5, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print("wrote", a.out + ".{png,pdf}")


if __name__ == "__main__":
    main()
