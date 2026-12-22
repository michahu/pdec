import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_erm_olmix import ARCHS, ARMS, SEEDS, TEXTWIDTH
from heads_compare import load

TEMPLATES = ("sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc")
BLIMP = ("distractor_agreement_relational_noun", "irregular_plural_subject_verb_agreement_1",
         "regular_plural_subject_verb_agreement_1")
THRESH = 0.90
MARKERS = {42: "o", 43: "s", 44: "^"}


def sva7(row):
    return (sum(row["pairs"][k]["acc"] for k in TEMPLATES) + sum(row["blimp"]["by_uid"][k] for k in BLIMP)) / 7


def milestone(root, arch, arm, seed):
    rows = [json.loads(l) for l in Path(root, arch, arm, f"s{seed}", "behaviour.jsonl").read_text().splitlines() if l]
    c = {r["step"]: sva7(r) for r in rows}
    steps = sorted(c)
    return next((s for s in steps if c[s] >= THRESH and all(c[t] >= THRESH - 0.03 for t in steps if t >= s)), None)


def head_idx(name):
    return int(name[1:].split("H")[0]), int(name.split("H")[1])


def summed(mass_run, root, arch, arm, seed):
    steps, M = load(root, arch, arm, seed)
    xs, S, share = [], [], []
    for i, st in enumerate(steps):
        if str(st) not in mass_run:
            continue
        imp = M["sva"][i].clip(min=0)
        m = np.zeros_like(imp)
        for h, v in mass_run[str(st)].items():
            m[head_idx(h)] = np.mean([v[k] for k in TEMPLATES])
        xs.append(st)
        S.append(float((imp * m).sum()))
        tot = float(imp.sum())
        share.append(S[-1] / tot if tot > 0 else 0.0)
    return xs, S, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mass", default="runs_olmix/concept_mass_attend_clause_subject.json")
    ap.add_argument("--root", default="runs_olmix/150M")
    ap.add_argument("--out", default="figures/olmix_formation")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    MASS = json.loads(Path(a.mass).read_text())
    fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH, 4.3), sharex=True,
                             gridspec_kw={"hspace": 0.18, "wspace": 0.22})
    strip = {"olmix": 1.17, "natural": 1.08}
    for j, (arch, title) in enumerate(ARCHS):
        top, bot = axes[0, j], axes[1, j]
        for arm, label, col in ARMS:
            for s in SEEDS:
                style = dict(color=col, lw=1.0, alpha=0.75, marker=MARKERS[s], ms=3.4, mfc=col, mec="white", mew=0.4)
                xs, S, share = summed(MASS[f"{arch}_{arm}_s{s}"], a.root, arch, arm, s)
                top.plot(xs, S, **style)
                bot.plot(xs, share, **style)
                m = milestone(a.root, arch, arm, s)
                if m is not None:
                    top.plot(m, strip[arm] * 2.5, marker=MARKERS[s], ms=4, color=col, mec="white", mew=0.4,
                             clip_on=False, ls="")
        top.set_ylim(0, 2.5)
        top.set_title(title, pad=30)
        bot.set_ylim(0, 0.7)
        bot.set_xlabel("training step")
        for ax in (top, bot):
            ax.set_xscale("log")
            ax.set_xlim(400, 6e4)
            ax.set_xticks([1e3, 1e4], ["1k", "10k"])
            ax.grid(axis="y", color="0.92", lw=0.5)
    for arm, label, col in ARMS:
        axes[0, 0].text(330, strip[arm] * 2.5, f"{label.split(' ')[0]}: SVA items $\\geq${THRESH * 100:.0f}%",
                        ha="right", va="center", fontsize=6, color=col)
    axes[0, 0].set_ylabel("SVA importance through\nclause-subject attention")
    axes[1, 0].set_ylabel("share of all heads'\nSVA importance")
    h1 = [plt.Line2D([], [], color=c, lw=1.2, label=l) for _, l, c in ARMS]
    h2 = [plt.Line2D([], [], color="0.35", marker=mk, ls="", ms=3.4, label=f"seed {s}") for s, mk in MARKERS.items()]
    fig.legend(handles=h1 + h2, frameon=False, loc="lower center", ncol=5, bbox_to_anchor=(0.52, -0.04),
               handletextpad=0.4, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(f"{a.out}.{ext}", dpi=200)
    print("wrote", a.out + ".{png,pdf}")


if __name__ == "__main__":
    main()
