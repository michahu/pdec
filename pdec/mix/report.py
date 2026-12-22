from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .complexity import load_eval, summarize_run

THRESH = "0.9"


def collect(exp, partial=False):
    runs = defaultdict(list)
    for d in sorted(Path(exp).glob("*/s*")):
        done = (d / "summary.json").exists()
        if done or (partial and (d / "eval.jsonl").exists() and (d / "args.json").exists()):
            s = summarize_run(d)
            runs[d.parent.name + ("" if done else "*")].append((d, s))
    return runs


def fmt(x):
    return "–" if x is None else (f"{x:.0f}" if isinstance(x, (int, float)) and abs(x) >= 100 else f"{x:.3g}")


def agg(vals):
    v = [np.inf if x is None else x for x in vals]
    m = float(np.median(v)) if v else None
    return None if m is None or not np.isfinite(m) else m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--out")
    ap.add_argument("--baseline", default="uniform")
    ap.add_argument("--partial", action="store_true", help="include runs cut short (marked with *)")
    args = ap.parse_args()
    exp = Path(args.exp)
    out = Path(args.out) if args.out else exp / "report"
    out.mkdir(parents=True, exist_ok=True)
    runs = collect(exp, args.partial)
    policies = sorted(runs, key=lambda p: (p != args.baseline, p))
    skills = runs[policies[0]][0][1]["skills"]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {p: plt.cm.tab10(i) for i, p in enumerate(policies)}

    fig, axes = plt.subplots(2, len(skills) + 1, figsize=(3.2 * (len(skills) + 1), 6), sharex=True)
    for p in policies:
        for d, _ in runs[p]:
            steps, sk, loss, acc, _ = load_eval(d)
            for k in range(len(skills)):
                axes[0, k].plot(steps, acc[:, k], color=colors[p], alpha=0.6, lw=1)
                axes[1, k].semilogy(steps, np.maximum(loss[:, k], 1e-5), color=colors[p], alpha=0.6, lw=1)
            axes[0, -1].plot(steps, acc.mean(1), color=colors[p], alpha=0.6, lw=1,
                             label=p if d == runs[p][0][0] else None)
            axes[1, -1].semilogy(steps, np.maximum(loss.mean(1), 1e-5), color=colors[p], alpha=0.6, lw=1)
    for k, s in enumerate(skills + ["mean"]):
        axes[0, k].set_title(s)
        axes[1, k].set_xlabel("step")
    axes[0, 0].set_ylabel("held-out accuracy")
    axes[1, 0].set_ylabel("held-out loss (nats)")
    axes[0, -1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=110)
    plt.close(fig)

    first_trace = {p: next((d for d, _ in runs[p] if (d / "train.npz").exists()), None) for p in policies}
    adaptive = [p for p in policies if first_trace[p] is not None
                and np.load(first_trace[p] / "train.npz")["weights"].std(0).max() > 1e-6]
    if adaptive:
        fig, axes = plt.subplots(1, len(adaptive), figsize=(5 * len(adaptive), 3.2), squeeze=False)
        for ax, p in zip(axes[0], adaptive):
            w = np.load(first_trace[p] / "train.npz")["weights"]
            ax.stackplot(np.arange(len(w)), w.T, labels=skills)
            ax.set_title(f"{p} weights ({first_trace[p].name})")
            ax.set_xlabel("step")
            ax.set_ylim(0, 1)
        axes[0, -1].legend(fontsize=7, loc="upper right")
        fig.tight_layout()
        fig.savefig(out / "weights.png", dpi=110)
        plt.close(fig)

    have_k = [(p, d) for p in policies for d, _ in runs[p] if (d / "programs_search.json").exists()]
    if have_k:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for p, d in have_k:
            ps = json.loads((d / "programs_search.json").read_text())
            steps, _, loss, _, _ = load_eval(d)
            cfg = json.loads((d / "args.json").read_text())
            area = np.concatenate([[0], np.cumsum(0.5 * (loss[1:] + loss[:-1]).mean(1) * np.diff(steps))]) \
                * cfg["batch_size"] / np.log(2)
            ks, dl = np.array(ps["steps"]), np.array([b["dl_bits"] for b in ps["best"]])
            prog = np.array([b["program_bits"] for b in ps["best"]])
            lab = p if d == [dd for pp, dd in have_k if pp == p][0] else None
            axes[0].plot(ks, prog, color=colors[p], lw=1, label=lab)
            axes[1].plot(np.interp(ks, steps, area), dl, color=colors[p], lw=1, label=lab)
        axes[0].set_xscale("symlog", linthresh=100)
        axes[0].set_xlabel("step")
        axes[0].set_ylabel("best program size (bits, deflate)")
        axes[1].set_xscale("log")
        axes[1].set_yscale("log")
        axes[1].set_xlabel("accumulated target-mixture code length (bits)")
        axes[1].set_ylabel("two-part code of the model's answers (bits)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "complexity.png", dpi=110)
        plt.close(fig)

    rep = {"exp": str(exp), "skills": skills, "policies": {}}
    lines = [f"# {exp.name}: mixing policies compared", "",
             "Seeds per policy: " + ", ".join(f"{p} {len(runs[p])}" for p in policies) +
             ". Medians over seeds; '–' = not reached within the run.", "",
             f"## Steps to {THRESH} held-out accuracy", "",
             "| policy | " + " | ".join(skills) + " | all skills | mean acc |", "|---" * (len(skills) + 3) + "|"]
    for p in policies:
        st = {s: agg([r["steps_to_acc"][THRESH][s] for _, r in runs[p]]) for s in skills + ["all", "mean"]}
        rep["policies"][p] = {"steps_to_acc": st}
        lines.append(f"| {p} | " + " | ".join(fmt(st[s]) for s in skills + ["all", "mean"]) + " |")
    base = rep["policies"].get(args.baseline, {}).get("steps_to_acc")
    if base:
        lines += ["", f"Speedup vs {args.baseline} (ratio of steps; >1 = faster):", ""]
        for p in policies:
            st = rep["policies"][p]["steps_to_acc"]
            sp = {s: (base[s] / st[s] if base[s] and st[s] else None) for s in skills + ["all", "mean"]}
            rep["policies"][p]["speedup"] = sp
            lines.append(f"- {p}: " + ", ".join(f"{s} {fmt(v)}" for s, v in sp.items()))
    have_samples = any("samples_to_acc" in r for p in policies for _, r in runs[p])
    if have_samples:
        lines += ["", f"## Own-skill samples seen when reaching {THRESH} accuracy (thousands, medians)", "",
                  "Equal across policies = the speedup is reallocation of samples; different = transfer.", "",
                  "| policy | " + " | ".join(skills) + " |", "|---" * (len(skills) + 1) + "|"]
        for p in policies:
            if not all("samples_to_acc" in r for _, r in runs[p]):
                continue
            sa = {s: agg([r["samples_to_acc"][THRESH][s] for _, r in runs[p]]) for s in skills}
            rep["policies"][p]["samples_to_acc"] = sa
            lines.append(f"| {p} | " + " | ".join("–" if sa[s] is None else f"{sa[s] / 1000:.0f}" for s in skills)
                         + " |")
    lines += ["", "## Final held-out accuracy", "", "| policy | " + " | ".join(skills) + " |",
              "|---" * (len(skills) + 1) + "|"]
    for p in policies:
        fa = {s: float(np.median([r["final"][s]["acc"] for _, r in runs[p]])) for s in skills}
        rep["policies"][p]["final_acc"] = fa
        lines.append(f"| {p} | " + " | ".join(f"{fa[s]:.3f}" for s in skills) + " |")
    lines += ["", "## Loss-curve areas (bits, medians)", "",
              "target = uniform target mixture, area above its final loss; target_abs = area above 0 "
              "(irreducible loss is 0); stream = prequential area of the policy's own training stream "
              "(Finzi et al. Eq. 8).", "",
              "| policy | target total | target_abs total | stream total | " +
              " | ".join(f"target_abs {s}" for s in skills) + " |", "|---" * (len(skills) + 4) + "|"]
    for p in policies:
        rs = [r for _, r in runs[p]]
        stream_vals = [r.get("stream_area_bits", {}).get("total", np.nan) for r in rs]
        a = {
            "target": float(np.median([r["target_area_bits"]["total"] for r in rs])),
            "target_abs": float(np.median([r["target_area_abs_bits"]["total"] for r in rs])),
            "stream": float(np.nanmedian(stream_vals)) if np.isfinite(stream_vals).any() else float("nan"),
            "target_abs_per_skill": {s: float(np.median([r["target_area_abs_bits"][s] for r in rs])) for s in skills},
        }
        rep["policies"][p]["areas"] = a
        lines.append(f"| {p} | {a['target']:.3g} | {a['target_abs']:.3g} | {a['stream']:.3g} | " +
                     " | ".join(f"{a['target_abs_per_skill'][s]:.3g}" for s in skills) + " |")
    if have_k:
        lines += ["", "## Decompiled programs (pdec.mix.program_search, final checkpoint, medians)", "",
                  "| policy | program bits | two-part code bits | final program |", "|---|---|---|---|"]
        for p in policies:
            fin = [json.loads((d / "programs_search.json").read_text())["best"][-1] for d, _ in runs[p]
                   if (d / "programs_search.json").exists()]
            if fin:
                desc = fin[0].get("program") or json.dumps(fin[0].get("support"))
                lines.append(f"| {p} | {np.median([f['program_bits'] for f in fin]):.0f} | "
                             f"{np.median([f['dl_bits'] for f in fin]):.0f} | {desc} |")
        lines += ["", "![complexity](complexity.png)"]
    lines += ["", "![curves](curves.png)", ""] + (["![weights](weights.png)", ""] if adaptive else [])
    (out / "REPORT.md").write_text("\n".join(lines))
    (out / "report.json").write_text(json.dumps(rep, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
