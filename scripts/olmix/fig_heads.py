import argparse
import itertools
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_erm_olmix import ARCHS, ARMS, TEXTWIDTH
from heads_compare import SEEDS, load, r

ROLES = [("sva", "SVA importance", "#2a78d6"), ("induction", "induction attention", "#eb6834"),
         ("prev", "previous-token attention", "#1baf7a")]
ARM_COL = {arm: c for arm, _, c in ARMS}
ARM_LAB = {arm: l for arm, l, _ in ARMS}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#c0461a", "#f2f1ed", "#1c5cab"])
K = 5


def save(fig, out):
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=200)
    print("wrote", out)


def fig_agree(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4), sharey=True)
    for ax, (arch, title) in zip(axes, ARCHS):
        R = runs[arch]
        steps = np.array(R[("natural", 42)][0])
        keep = steps > 0
        ax.axhline(0, color="0.75", lw=0.6, zorder=0)
        for m, label, col in ROLES:
            same = [np.mean([r(R[("natural", s)][1][m][i], R[("olmix", s)][1][m][i]) for s in SEEDS])
                    for i in range(len(steps))]
            base = [np.mean([r(R[(arm, a)][1][m][i], R[(arm, b)][1][m][i]) for arm in ("natural", "olmix")
                             for a, b in itertools.combinations(SEEDS, 2)]) for i in range(len(steps))]
            ax.plot(steps[keep], np.array(same)[keep], color=col)
            ax.plot(steps[keep], np.array(base)[keep], color=col, ls=":", lw=1.0)
        ax.set_xscale("log")
        ax.set_xlim(500, 5e4)
        ax.set_ylim(-0.15, 1.0)
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.grid(axis="y", color="0.92", lw=0.5)
    axes[0].set_ylabel("head-map correlation $r$")
    roles = [Line2D([], [], color=c, label=l) for _, l, c in ROLES]
    styles = [Line2D([], [], color="0.3", label="ERM vs OLMix, same seed (same init)"),
              Line2D([], [], color="0.3", ls=":", lw=1.0, label="different seeds (baseline)")]
    handles = [roles[0], styles[0], roles[1], styles[1], roles[2]]
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.84))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=3, handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
    save(fig, out)


def fig_maps(runs, out, seed=42):
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.6), gridspec_kw={"hspace": 0.45})
    for row, (arch, title) in enumerate(ARCHS):
        maps = {arm: runs[arch][(arm, seed)][1]["sva"][-1] for arm, _, _ in ARMS}
        vmax = max(np.abs(m).max() for m in maps.values())
        norm = TwoSlopeNorm(0, -vmax, vmax)
        L, H = maps["natural"].shape
        top = np.argsort(maps["natural"].ravel())[-K:]
        for col, (arm, label, _) in enumerate(ARMS):
            ax = axes[row, col]
            im = ax.imshow(maps[arm], cmap=DIVERGING, norm=norm, origin="lower", aspect="auto")
            for h in top:
                ax.add_patch(Rectangle((h % H - 0.5, h // H - 0.5), 1, 1, fill=False, ec="0.1", lw=1.0))
            if row == 0:
                ax.set_title(label)
            ax.set_xticks(range(0, H, 2))
            ax.set_yticks(range(0, L, 2))
            ax.set_xlabel("head")
            if col == 0:
                ax.set_ylabel(f"{title}\nlayer")
            for s in ax.spines.values():
                s.set_visible(False)
        cb = fig.colorbar(im, ax=axes[row].tolist(), shrink=0.85, pad=0.02)
        cb.set_label("SVA importance\n(logit-diff drop)", fontsize=7)
        cb.outline.set_visible(False)
    fig.text(0.01, 0.0, f"Step 50k, seed {seed}. Boxes: ERM's top-{K} SVA heads, at the same positions in OLMix "
             "(same initialisation).", fontsize=6.5, color="0.35")
    save(fig, out)


def fig_sets(runs, out):
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, 2.4))
    for ax, (arch, title) in zip(axes, ARCHS):
        R = runs[arch]
        steps = np.array(R[("natural", 42)][0])
        keep = steps > 0
        curves = {}
        for owner in ("natural", "olmix"):
            for run_arm in ("natural", "olmix"):
                ys = []
                for s in SEEDS:
                    top = np.argsort(R[(owner, s)][1]["sva"][-1].ravel())[-K:]
                    x = R[(run_arm, s)][1]["sva"].reshape(len(steps), -1)
                    ys.append(x[:, top].sum(1))
                curves[(owner, run_arm)] = np.mean(ys, 0)
        for (owner, run_arm), y in curves.items():
            ax.plot(steps[keep], y[keep], color=ARM_COL[run_arm], ls="-" if owner == run_arm else "--")
        ax.set_xscale("log")
        ax.set_xlim(500, 5e4)
        ax.set_title(title)
        ax.set_xlabel("training step")
        ax.grid(axis="y", color="0.92", lw=0.5)
    axes[0].set_ylabel(f"SVA importance of\na top-{K} head set (sum)")
    handles = [Line2D([], [], color=ARM_COL[a], label=f"measured in {ARM_LAB[a]}") for a in ("natural", "olmix")] + \
              [Line2D([], [], color="0.3", label="the run's own top-5 heads"),
               Line2D([], [], color="0.3", ls="--", label="the other arm's top-5 heads")]
    fig.tight_layout(w_pad=2.5, rect=(0, 0, 1, 0.86))
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=4, handlelength=1.8, bbox_to_anchor=(0.5, 1.0))
    save(fig, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--out", default="figures/olmix_heads")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    runs = {arch: {(arm, s): load(a.root, arch, arm, s) for arm in ("natural", "olmix") for s in SEEDS}
            for arch, _ in ARCHS}
    fig_agree(runs, a.out + "_agree")
    fig_maps(runs, a.out + "_maps")
    fig_sets(runs, a.out + "_sets")


if __name__ == "__main__":
    main()
