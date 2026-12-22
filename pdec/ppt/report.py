from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CURVES = [("c4_loss", "C4 val loss", lambda r: r["c4_loss"]),
          ("blimp", "BLiMP (full sentence)", lambda r: r["blimp"]["overall"]),
          ("sva_nounpp", "SVA nounpp acc", lambda r: r["pairs"]["sva_nounpp"]["acc"]),
          ("sva_rc", "SVA rc acc", lambda r: r["pairs"]["sva_rc"]["acc"]),
          ("legal_close", "Shuffle-Dyck legal-close mass", lambda r: r["formal"]["shuffle"]["legal_close"]),
          ("dyck_nested_top", "k-Dyck stack-top acc", lambda r: r["pairs"]["dyck_nested_top"]["acc"])]


def load_evals(run):
    rows = [json.loads(l) for l in Path(run, "evals.jsonl").read_text().splitlines() if l]
    return sorted(rows, key=lambda r: r["step"])


def steps_to_reach(steps, loss, target):
    idx = np.flatnonzero(np.asarray(loss) <= target)
    return int(steps[idx[0]]) if idx.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arms", nargs="+", help="name=run_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="c4_only")
    ap.add_argument("--transfer_from", default="imp_dyck_shuffle")
    ap.add_argument("--transfer_to", default="imp_sva_nounpp")
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = dict(a.split("=", 1) for a in args.arms)
    ev = {n: load_evals(p) for n, p in arms.items() if Path(p, "evals.jsonl").exists()}
    rep = {"arms": arms, "final": {}, "steps_to_baseline_final_loss": {}}

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, (key, title, fn) in zip(axes.flat, CURVES):
        for n, rows in ev.items():
            xs = [max(r["step"], 1) for r in rows]
            try:
                ys = [fn(r) for r in rows]
            except KeyError:
                continue
            ax.plot(xs, ys, marker=".", label=n)
        ax.set_xscale("log")
        ax.set_title(title)
        ax.set_xlabel("C4 step (step 0 plotted at 1)")
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=120)

    if args.baseline in ev:
        b = ev[args.baseline]
        target = b[-1]["c4_loss"]
        for n, rows in ev.items():
            s = steps_to_reach(np.array([r["step"] for r in rows]), [r["c4_loss"] for r in rows], target)
            rep["steps_to_baseline_final_loss"][n] = s
    for n, rows in ev.items():
        r = rows[-1]
        rep["final"][n] = {"step": r["step"], **{k: fn(r) for k, _, fn in CURVES if _safe(fn, r) is not None}}

    heads = {n: np.load(Path(p, "heads.npz")) for n, p in arms.items() if Path(p, "heads.npz").exists()}
    meta = {n: json.loads(Path(p, "heads_meta.json").read_text()) for n, p in arms.items()
            if Path(p, "heads_meta.json").exists()}
    rep["transfer"] = {}
    for n, z in heads.items():
        maps = [("sd_unmatched", "Shuffle-Dyck: unmatched opens (lift)"), ("sd_partner", "Shuffle-Dyck: partner (lift)"),
                ("kd_top", "k-Dyck: stack top (lift)"), (args.transfer_from, args.transfer_from),
                (args.transfer_to, args.transfer_to), ("qk_cos", "QK cos to init")]
        maps = [(k, t) for k, t in maps if k in z.files]
        fig, axes = plt.subplots(2, len(maps), figsize=(3.2 * len(maps), 6), squeeze=False)
        chance = meta.get(n, {}).get("chance", {})
        for c, (k, t) in enumerate(maps):
            for r, si in enumerate((0, -1)):
                v = z[k][si]
                if k + "_base" in chance:
                    v = v / max(chance[k + "_base"], 1e-9)
                im = axes[r, c].imshow(v, aspect="auto", cmap="viridis")
                axes[r, c].set_title(f"{t}\nstep {int(z['steps'][si])}", fontsize=8)
                axes[r, c].set_xlabel("head")
                axes[r, c].set_ylabel("layer")
                fig.colorbar(im, ax=axes[r, c], fraction=0.046)
        fig.tight_layout()
        fig.savefig(out / f"heads_{n}.png", dpi=110)
        if args.transfer_from in z.files and args.transfer_to in z.files:
            a, bb = z[args.transfer_from][0].ravel(), z[args.transfer_to][-1].ravel()
            top = np.argsort(-a)[:12]
            rep["transfer"][n] = {
                "spearman_from0_to_last": _spearman(a, bb),
                "top12_from_heads": [divmod(int(i), z[args.transfer_to].shape[2]) for i in top],
                "top12_share_of_to_importance": float(np.clip(bb, 0, None)[top].sum() / max(np.clip(bb, 0, None).sum(), 1e-9)),
                "chance": len(top) / a.size,
            }
    if heads:
        fig, axes = plt.subplots(1, len(heads), figsize=(5 * len(heads), 4), squeeze=False)
        for ax, (n, z) in zip(axes[0], heads.items()):
            if args.transfer_from in z.files and args.transfer_to in z.files:
                ax.scatter(z[args.transfer_from][0].ravel(), z[args.transfer_to][-1].ravel(), s=10)
                ax.set_xlabel(f"{args.transfer_from} @ step {int(z['steps'][0])}")
                ax.set_ylabel(f"{args.transfer_to} @ step {int(z['steps'][-1])}")
                ax.set_title(n)
        fig.tight_layout()
        fig.savefig(out / "transfer.png", dpi=120)

    (out / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    lines = ["# Pre-pretraining: circuits with and without", "", "## Final behaviour", "",
             "| arm | step | " + " | ".join(k for k, _, _ in CURVES) + " |", "|---|---|" + "---|" * len(CURVES)]
    for n, f in rep["final"].items():
        lines.append(f"| {n} | {f['step']} | " + " | ".join(f"{f[k]:.3f}" if k in f else "–" for k, _, _ in CURVES) + " |")
    if rep["steps_to_baseline_final_loss"]:
        lines += ["", f"C4 steps to reach the {args.baseline} final loss: " +
                  ", ".join(f"{n} {s}" for n, s in rep["steps_to_baseline_final_loss"].items())]
    if rep["transfer"]:
        lines += ["", f"## Head transfer ({args.transfer_from} at stage-2 step 0 -> {args.transfer_to} at the end)", ""]
        for n, t in rep["transfer"].items():
            lines.append(f"- {n}: Spearman {t['spearman_from0_to_last']:.3f}; the 12 most {args.transfer_from}-important "
                         f"heads carry {t['top12_share_of_to_importance']:.1%} of positive {args.transfer_to} importance "
                         f"({t['chance']:.1%} at random)")
    lines += ["", "![curves](curves.png)", ""] + [f"![{n}](heads_{n}.png)" for n in heads] + ["", "![transfer](transfer.png)"]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def _safe(fn, r):
    try:
        return fn(r)
    except KeyError:
        return None


def _ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


if __name__ == "__main__":
    main()
