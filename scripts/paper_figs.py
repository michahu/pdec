import argparse
import json
import os
from pathlib import Path

import matplotlib
from matplotlib import colors as mcolors
from matplotlib.patches import Patch

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.4,
    "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
TEXTWIDTH = 6.5

ARMS = [("c4_only", "C4 only", "#e8692c"), ("shuff_dyck500_c4", "Shuffle Dyck, full transfer", "#2a6fd1"),
        ("r_sd500_mlp", "Shuffle Dyck, MLPs only", "#7d4fc2"), ("r_sd500_blocks", "Shuffle Dyck, blocks", "#c23a78"),
        ("rand500_c4", "random tokens", "#1a9b6c")]
SEEDS = ["s0", "s1", "s2"]
STEPS = [0, 250, 500, 1000, 2000, 10000]
POL = {"skillit": ("Skill-it", "#2a6fd1"), "uniform": ("ERM (uniform)", "#e8692c")}


def load(data_dir):
    global SEEDS
    D = json.loads((data_dir / "figdata.json").read_text())
    have = [s for s in ["s0", "s1", "s2", "s3407"] if all(f"{k}/{s}" in D["ppt_seed"] for k, _, _ in ARMS)]
    SEEDS = [s for s in SEEDS if s in have] if all(s in have for s in SEEDS) else have
    return D, json.loads((data_dir / "lego_seed_table.json").read_text())


def fig_ppt_attention(D, out):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.5, 2.1))
    x = np.arange(len(STEPS))
    for i, (k, lab, c) in enumerate(ARMS):
        per = np.array([D["ppt_seed"][f"{k}/{s}"]["best"] for s in SEEDS])
        off = (i - 2) * 0.06
        ax.scatter(np.repeat(x + off, len(SEEDS)), per.T.ravel(), s=5, color=c, alpha=0.35, lw=0)
        ax.plot(x + off, per.mean(0), color=c, marker="o", ms=2.5, label=lab)
    ax.axhline(0.08, color="0.6", lw=0.6, ls=":")
    ax.text(len(STEPS) - 1, 0.085, "chance", ha="right", va="bottom", fontsize=6.5, color="0.4")
    ax.axvspan(0.75, 2.25, color="0.92", zorder=0)
    ax.set_xticks(x, [f"{s:,}" for s in STEPS])
    ax.set_xlabel("C4 step (scanned checkpoints)")
    ax.set_ylabel("clause-subject attention\n(best head, worst template)")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=5.8, handlelength=1.0, columnspacing=0.8)
    fig.savefig(out / "ppt_attention.pdf")
    plt.close(fig)


def fig_ppt_gap(D, out):
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.5, 2.1))
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    for i, (k, lab, c) in enumerate(ARMS[1:]):
        d = np.array(D["ppt_dtrain"][k])
        ax.fill_between(d[:, 0], d[:, 2], d[:, 3], color=c, alpha=0.15, lw=0)
        ax.plot(d[:, 0], d[:, 1], color=c, label=lab)
        md = [np.mean([D["ppt_seed"][f"{k}/{s}"]["best"][j] - D["ppt_seed"][f"c4_only/{s}"]["best"][j] for s in SEEDS])
              for j in range(1, 6)]
        ax2.scatter(np.array(STEPS[1:]) * (1 + 0.04 * (i - 1.5)), md, s=12, facecolor="white", edgecolor=c, lw=1, zorder=3)
    ax.axhline(0, color="0.2", lw=0.6)
    ax.set_xscale("log")
    ax.set_xlim(240, 10500)
    ax.set_xticks([250, 500, 1000, 2000, 5000, 10000], ["250", "500", "1k", "2k", "5k", "10k"])
    ax.set_ylim(-0.22, 0.24)
    ax2.set_ylim(-0.55, 0.60)
    ax.set_xlabel("C4 step (log scale)")
    ax.set_ylabel(r"$\Delta$ training loss vs. C4 only (nats, lines)")
    ax2.set_ylabel(r"$\Delta$ subject attention (dots)")
    ax.legend(frameon=False, fontsize=6.2, loc="upper right", handlelength=1.2)
    fig.savefig(out / "ppt_gap.pdf")
    plt.close(fig)


def _tint(hex_color, white_frac):
    rgb = np.array(mcolors.to_rgb(hex_color))
    return tuple(rgb * (1.0 - white_frac) + white_frac)


def _shade(hex_color, black_frac):
    rgb = np.array(mcolors.to_rgb(hex_color))
    return tuple(rgb * (1.0 - black_frac))


def fig_ppt_knockout(D, out):
    arm_labels = [
        "C4 only",
        "Shuffle Dyck\n(full)",
        "Shuffle Dyck\n(MLPs only)",
        "Shuffle Dyck\n(blocks)",
        "Random\ntokens",
    ]
    fig, ax = plt.subplots(figsize=(5.5, 2.35))
    x = np.arange(len(ARMS))
    w = 0.24
    offsets = [-0.26, 0.0, 0.26]
    styles = [
        ("salience head", "////", 0.78, 0.0),
        ("subject head",  None,   0.00, 0.0),
        ("whole circuit", "xxxx", 0.35, 0.25),
    ]
    for i, (k, _lab, c) in enumerate(ARMS):
        rows = [D["ppt_ko"][f"{k}/{s}"] for s in SEEDS]
        for j, (name, hatch, white_f, dark_f) in enumerate(styles):
            vals = [r[j] for r in rows if r[j] is not None]
            mean = float(np.mean(vals))
            sem = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            fc = _tint(c, white_f)
            ec = _shade(c, dark_f) if hatch else c
            ax.bar(
                x[i] + offsets[j], mean, width=w,
                facecolor=fc, edgecolor=ec, hatch=hatch, linewidth=0.75, zorder=3,
            )
            ax.errorbar(
                x[i] + offsets[j], mean, yerr=sem,
                fmt="none", ecolor="0.18", elinewidth=0.85, capsize=2.2, capthick=0.85, zorder=4,
            )
    ax.set_xticks(x, arm_labels, fontsize=7.2)
    ax.set_xlim(-0.55, len(ARMS) - 0.45)
    ax.set_ylim(0, 0.46)
    ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax.set_ylabel("pair-match drop when knocked out\n(original model, worst of nounpp / rc)")
    ax.grid(axis="y", color="0.90", lw=0.5, zorder=0)
    g = "#555555"
    handles = [
        Patch(facecolor=_tint(g, wf), edgecolor=_shade(g, df) if h else g, hatch=h, linewidth=0.75, label=name)
        for name, h, wf, df in styles
    ]
    ax.legend(handles=handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14),
              fontsize=7.2, handlelength=1.8, columnspacing=1.5)
    fig.savefig(out / "ppt_knockout.pdf")
    plt.close(fig)


def fig_lego_formation(D, T, out, lego_10seeds=None):
    if lego_10seeds is not None:
        steps = sorted(lego_10seeds["meta"]["steps_evaluated"])
        curves = lego_10seeds["curves"]
        fig, ax = plt.subplots(figsize=(4.05, 2.25))
        for p, (lab, c) in POL.items():
            means, sems = [], []
            for st in steps:
                vals = [curves[f"{p}/s{s}"][str(st)]["best_C"] for s in range(10)
                        if f"{p}/s{s}" in curves and str(st) in curves[f"{p}/s{s}"]]
                means.append(float(np.mean(vals)))
                sems.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0)
            xs = np.array(steps, dtype=float)
            m = np.array(means)
            se = np.array(sems)
            ax.fill_between(xs, m - se, m + se, color=c, alpha=0.20, lw=0, zorder=2)
            ax.plot(xs, m, color=c, lw=1.6, marker="o", ms=2.6, mfc=c, mec="white", mew=0.35, label=lab, zorder=3)
        ax.axhline(0.50, color="0.55", lw=0.75, ls="--", zorder=1)
        ax.text(400, 0.515, "0.5 lookup cutoff", ha="left", va="bottom", fontsize=6.4, color="0.4")
        ax.axhline(0.16, color="0.72", lw=0.6, ls=":", zorder=1)
        ax.text(30200, 0.172, "chance", ha="right", va="bottom", fontsize=6.2, color="0.5")
        ax.set_xlim(-500, 31000)
        ax.set_ylim(0.0, 0.85)
        ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
        ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xlabel("training step")
        ax.set_ylabel("own-clause attention\n(best head, original model)")
        ax.grid(axis="y", color="0.90", lw=0.5, zorder=0)
        ax.legend(frameon=False, loc="upper left", fontsize=7.0, handlelength=1.4)
        fig.savefig(out / "lego_formation.pdf")
        plt.close(fig)
        return
    seeds = [("s0", "o"), ("s1", "s"), ("s2", "^")]
    fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.72, 2.35))
    strip = {"skillit": 1.13, "uniform": 1.06}
    for s, mk in seeds:
        for p, (lab, c) in POL.items():
            pts = sorted((int(k.split("/")[2]), v["bestC"][1]) for k, v in T.items() if k.startswith(f"{p}/{s}/"))
            xs, ys = zip(*pts)
            ax.plot(xs, ys, color=c, lw=1.0, alpha=0.75, marker=mk, ms=3.6, mfc=c, mec="white", mew=0.4)
            tr = D["lego"][f"{p}/{s}"]["transition"]
            if tr is not None:
                ax.plot(tr, strip[p], marker=mk, ms=4, color=c, mec="white", mew=0.4, clip_on=False, ls="")
            else:
                ax.plot(31500, strip[p], marker=mk, ms=4, mfc="white", mec=c, mew=0.9, clip_on=False, ls="")
    for p, y in strip.items():
        ax.text(-600, y, f"{POL[p][0].split(' ')[0]} learns task", ha="right", va="center", fontsize=6, color=POL[p][1])
    ax.text(31900, strip["uniform"] - 0.045, "not by\n30k", ha="center", va="top", fontsize=5.2, color=POL["uniform"][1])
    ax.set_xlim(0, 31000)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"])
    ax.set_xlabel("training step")
    ax.set_ylabel("own-clause attention\n(best head, original model)")
    h1 = [plt.Line2D([], [], color=c, lw=1.2, label=lab) for lab, c in POL.values()]
    h2 = [plt.Line2D([], [], color="0.35", marker=mk, ls="", ms=3.6, label=f"seed {s[1:]}") for s, mk in seeds]
    gap = plt.Line2D([], [], ls="", label=" ")
    ax.legend(handles=h1 + [gap] + h2, frameon=False, loc="upper left", bbox_to_anchor=(1.06, 0.95), fontsize=6.3,
              handletextpad=0.4)
    fig.savefig(out / "lego_formation.pdf")
    plt.close(fig)


def fig_olmix_speedup(speedup, out):
    col = "#2a6fd1"
    markers = {42: "o", 43: "s", 44: "^"}
    not_y = {43: 9.8, 44: 12.6}
    thresholds = np.round(np.arange(0.80, 0.931, 0.01), 2)
    fig, axes = plt.subplots(1, 2, figsize=(5.3, 2.15), sharey=True, gridspec_kw={"wspace": 0.14})
    for ax, (title, pdata) in zip(axes, speedup.items()):
        by_thr = {t: [] for t in thresholds}
        for s in (42, 43, 44):
            xs, ys = zip(*pdata[str(s)])
            ax.plot(xs, ys, color=col, lw=1.0, alpha=0.65, marker=markers[s], ms=3.6,
                    mfc=col, mec="white", mew=0.45, zorder=3)
            for t, v in pdata[str(s)]:
                by_thr[round(t, 2)].append(v)
        for s, ts in pdata["not50k"].items():
            for t in ts:
                ax.plot(t, not_y[int(s)], marker=markers[int(s)], ms=4.0, mfc="white", mec=col, mew=0.95, ls="", zorder=4)
        gm_x = [t for t in thresholds if by_thr[t]]
        gm_y = [float(np.exp(np.mean(np.log(by_thr[t])))) for t in gm_x]
        ax.plot(gm_x, gm_y, color="0.1", lw=1.8, zorder=5)
        ax.axhline(1.0, color="0.55", lw=0.7, zorder=1)
        ax.set_yscale("log", base=2)
        ax.set_ylim(0.7, 16.0)
        ax.set_yticks([1, 2, 4, 8], ["1×", "2×", "4×", "8×"])
        ax.set_xlim(0.793, 0.937)
        ax.set_xticks([0.80, 0.85, 0.90], ["0.80", "0.85", "0.90"])
        ax.set_title(title, fontsize=9.0, pad=5)
        ax.set_xlabel("SVA accuracy threshold")
        ax.grid(axis="y", color="0.90", lw=0.5, zorder=0)
        ax.text(0.913, 11.2, "ERM not by 50k:", ha="right", va="center", fontsize=6.6, color="0.35")
    axes[0].set_ylabel("OLMix speed-up\n(ERM steps / OLMix steps)")
    handles = [
        plt.Line2D([], [], color=col, marker=markers[s], ms=3.8, lw=1.0, alpha=0.75, label=f"seed {s}")
        for s in (42, 43, 44)
    ] + [plt.Line2D([], [], color="0.1", lw=1.8, label="mean over seeds")]
    fig.legend(handles=handles, frameon=False, loc="upper center", ncol=4,
               bbox_to_anchor=(0.52, -0.12), fontsize=7.0, columnspacing=1.4)
    fig.savefig(out / "olmix_speedup.pdf")
    plt.close(fig)


SIZE_COLORS = ["#7d4fc2", "#2a6fd1", "#e8692c", "#1a9b6c", "#c23a78"]


def fig_pythia(data, out):
    sizes, depths_by_role = data["pythia_sizes"], data["pythia_roles"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTWIDTH, 1.9), gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.45})
    for r, (role, depths) in enumerate(depths_by_role):
        y = len(depths_by_role) - 1 - r
        a1.plot([min(depths[1:4]), max(depths[1:4])], [y, y], color="0.75", lw=1)
        for j, ((sz, held), d) in enumerate(zip(sizes, depths)):
            c = SIZE_COLORS[j]
            a1.scatter(d, y + (j - 2) * 0.09, s=18, facecolor="white" if held else c, edgecolor=c, lw=1.1, zorder=3,
                       label=f"{sz}{' (held out)' if held else ''}" if r == 0 else None)
    a1.set_yticks(range(len(depths_by_role)), [r for r, _ in depths_by_role][::-1])
    a1.set_xlim(-0.03, 1.03)
    a1.set_xlabel("relative depth of the head")
    a1.legend(frameon=False, fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.32), handletextpad=0.2,
              columnspacing=0.8)
    roles, tv, null = data["roles"], data["tv"], data["null"]
    x = np.arange(len(roles))
    for xs, rng, c, lab in ((x - 0.18, tv, "#2a6fd1", "corresponding heads"), (x + 0.18, null, "0.65", "depth-matched null")):
        mid = [np.mean(r) for r in rng]
        err = [[m - r[0] for m, r in zip(mid, rng)], [r[1] - m for m, r in zip(mid, rng)]]
        a2.bar(xs, mid, width=0.34, color=c, yerr=err, error_kw={"lw": 0.7, "capsize": 1.5}, label=lab)
    a2.set_xticks(x, roles)
    a2.set_ylabel("attention TV distance\n(same prompts, original models)")
    a2.set_ylim(0, 0.8)
    a2.legend(frameon=False, fontsize=6.2, loc="upper right")
    fig.savefig(out / "pythia_heads.pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("PDEC_FIG_DATA", "./docs/tmlr"),
                    help="directory containing figdata.json and lego_seed_table.json")
    ap.add_argument("--out", default="./figures", help="output directory for generated PDFs")
    ap.add_argument("--only", nargs="*", default=None,
                    help="optional subset of figures: ppt_attention ppt_gap ppt_knockout lego_formation olmix_speedup pythia_heads")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data)
    D, T = load(data_dir)
    lego10_path = data_dir / "lego_10seeds_curves.json"
    lego10 = json.loads(lego10_path.read_text()) if lego10_path.exists() else None
    want = set(args.only) if args.only else {"ppt_attention", "ppt_gap", "ppt_knockout", "lego_formation", "olmix_speedup", "pythia_heads"}
    if "ppt_attention" in want:
        fig_ppt_attention(D, out)
    if "ppt_gap" in want:
        fig_ppt_gap(D, out)
    if "ppt_knockout" in want:
        fig_ppt_knockout(D, out)
    if "lego_formation" in want:
        fig_lego_formation(D, T, out, lego_10seeds=lego10)
    if "olmix_speedup" in want:
        fig_olmix_speedup(D["olmix_speedup"], out)
    if "pythia_heads" in want:
        fig_pythia(D["pythia_heads"], out)
    print("wrote", sorted(p.name for p in out.glob("*.pdf")))


if __name__ == "__main__":
    main()
