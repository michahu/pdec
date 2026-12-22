import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig_formation as ff
from fig_erm_olmix import ARCHS, SEEDS, TEXTWIDTH

COL = "#2a6fd1"
THRESHOLDS = np.round(np.arange(0.80, 0.931, 0.01), 2)
YMAX = 8
NOT_Y = {42: 10.0, 43: 11.6, 44: 13.4}


def milestone_at(root, arch, arm, s, x):
    ff.THRESH = x
    return ff.milestone(root, arch, arm, s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", default="runs_olmix/concept_mass_attend_clause_subject.json")
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--out", default="figures/olmix_formation_delta")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    MASS = json.loads(Path(a.mass).read_text())
    fig, axes = plt.subplots(3, 2, figsize=(TEXTWIDTH, 5.6), gridspec_kw={"hspace": 0.5, "wspace": 0.25})
    for j, (arch, title) in enumerate(ARCHS):
        sp, dS, dsh = axes[:, j]
        ratios, dSs, dshs = [], [], []
        for s in SEEDS:
            mk = ff.MARKERS[s]
            style = dict(color=COL, lw=0.9, alpha=0.6, marker=mk, ms=3.2, mfc=COL, mec="white", mew=0.4)
            r = []
            for x in THRESHOLDS:
                e, o = milestone_at(a.root, arch, "natural", s, x), milestone_at(a.root, arch, "olmix", s, x)
                r.append(e / o if e and o else np.nan)
                if o and not e:
                    sp.plot(x, NOT_Y[s], marker=mk, ms=3.4, mfc="white", mec=COL, mew=0.8, clip_on=False, ls="")
            sp.plot(THRESHOLDS, r, **style)
            ratios.append(r)
            xs, S_o, sh_o = ff.summed(MASS[f"{arch}_olmix_s{s}"], a.root, arch, "olmix", s)
            xe, S_e, sh_e = ff.summed(MASS[f"{arch}_natural_s{s}"], a.root, arch, "natural", s)
            assert xs == xe
            dSs.append(np.subtract(S_o, S_e))
            dshs.append(np.subtract(sh_o, sh_e))
            dS.plot(xs, dSs[-1], **style)
            dsh.plot(xs, dshs[-1], **style)
        with np.errstate(all="ignore"):
            gm = np.exp(np.nanmean(np.log(ratios), 0))
        sp.plot(THRESHOLDS, gm, color="0.1", lw=1.6)
        dS.plot(xs, np.mean(dSs, 0), color="0.1", lw=1.6)
        dsh.plot(xs, np.mean(dshs, 0), color="0.1", lw=1.6)
        sp.set_yscale("log", base=2)
        sp.set_ylim(0.7, YMAX)
        sp.set_yticks([1, 2, 4], ["1×", "2×", "4×"])
        sp.set_xlabel("SVA accuracy threshold")
        sp.set_title(title, pad=24)
        sp.axhline(1, color="0.55", lw=0.7, zorder=0)
        for ax in (dS, dsh):
            ax.axhline(0, color="0.55", lw=0.7, zorder=0)
            ax.set_xscale("log")
            ax.set_xlim(400, 6e4)
            ax.set_xticks([1e3, 1e4], ["1k", "10k"])
            ax.set_xlabel("training step")
        dS.set_ylim(-0.4, 0.8)
        dsh.set_ylim(-0.12, 0.2)
        for ax in axes[:, j]:
            ax.grid(axis="y", color="0.92", lw=0.5)
    for ax in axes[0]:
        ax.text(0.935, NOT_Y[43], "ERM not\nby 50k", ha="left", va="center", fontsize=5.8, color="0.35")
    axes[0, 0].set_ylabel("OLMix speed-up\n(ERM steps / OLMix steps)")
    axes[1, 0].set_ylabel("$\\Delta$ SVA importance through\nclause-subject attention")
    axes[2, 0].set_ylabel("$\\Delta$ share of heads'\nSVA importance")
    h = [plt.Line2D([], [], color=COL, marker=mk, ms=3.2, lw=0.9, alpha=0.6, label=f"seed {s}")
         for s, mk in ff.MARKERS.items()] + [plt.Line2D([], [], color="0.1", lw=1.6, label="mean over seeds")]
    fig.legend(handles=h, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02),
               title="OLMix minus ERM, same seed (same initialisation)", title_fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print("wrote", a.out + ".{png,pdf}")


if __name__ == "__main__":
    main()
