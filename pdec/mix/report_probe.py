from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .complexity import load_eval


def series(pr, sk, d):
    out = {}
    for h in range(d + 1):
        out[f"lookup{h}"] = np.array([max(np.max(c["attn"][sk][r][f"hop{h}"]) for r in ("qvar", "qeq", "qval"))
                                      for c in pr["ckpts"]])
        out[f"pointer{h}"] = np.array([max(c["probes"][sk][f"hop{h}_id"]) for c in pr["ckpts"]])
        out[f"value{h}"] = np.array([max(c["probes"][sk][f"hop{h}_val"]) for c in pr["ckpts"]])
    out["answer_probe"] = np.array([max(c["probes"][sk]["answer"]) for c in pr["ckpts"]])
    return out


def clause_series(pr):
    def mx(c, role, concept):
        return max(max(layer[role].get(concept, [0])) for layer in c["clause_attn"]["depth0"])
    return {"def_head": np.array([mx(c, "arg", "parent") for c in pr["ckpts"]]),
            "use_head": np.array([mx(c, "lhs", "child") for c in pr["ckpts"]])}


def first(steps, x, thr):
    i = np.flatnonzero(x >= thr)
    return int(steps[i[0]]) if i.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp")
    ap.add_argument("--out")
    ap.add_argument("--att_thr", type=float, default=0.5)
    ap.add_argument("--probe_thr", type=float, default=0.9)
    args = ap.parse_args()
    exp = Path(args.exp)
    out = Path(args.out) if args.out else exp / "report"
    out.mkdir(parents=True, exist_ok=True)
    runs = defaultdict(list)
    for p in sorted(exp.glob("*/s*/probe.json")):
        runs[p.parent.parent.name].append((p.parent, json.loads(p.read_text())))
    policies = sorted(runs, key=lambda p: (p != "uniform", p))
    pr0 = runs[policies[0]][0][1]
    skills = list(pr0["ckpts"][0]["attn"])
    K = len(skills)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    colors = {p: plt.cm.tab10(i) for i, p in enumerate(policies)}
    rows = ["acc", "lookup", "pointer", "value"]
    fig, axes = plt.subplots(len(rows), K, figsize=(3.4 * K, 2.6 * len(rows)), sharex=True, squeeze=False)
    table = defaultdict(lambda: defaultdict(list))
    for p in policies:
        for run, pr in runs[p]:
            steps = np.array(pr["steps"])
            es, _, _, acc, _ = load_eval(run)
            for d, sk in enumerate(skills):
                s = series(pr, sk, d)
                axes[0, d].plot(es, acc[:, d], color=colors[p], lw=1, alpha=0.7,
                                label=p if run == runs[p][0][0] and d == 0 else None)
                table[(p, sk)]["acc"].append(first(es, acc[:, d], 0.9))
                for h in range(d + 1):
                    ls = ["-", "--", ":", "-."][h % 4]
                    axes[1, d].plot(steps, s[f"lookup{h}"], color=colors[p], ls=ls, lw=1, alpha=0.7)
                    axes[2, d].plot(steps, s[f"pointer{h}"], color=colors[p], ls=ls, lw=1, alpha=0.7)
                    axes[3, d].plot(steps, s[f"value{h}"], color=colors[p], ls=ls, lw=1, alpha=0.7)
                    table[(p, sk)][f"lookup{h}"].append(first(steps, s[f"lookup{h}"], args.att_thr))
                    table[(p, sk)][f"pointer{h}"].append(first(steps, s[f"pointer{h}"], args.probe_thr))
                    table[(p, sk)][f"value{h}"].append(first(steps, s[f"value{h}"], args.probe_thr))
    for d, sk in enumerate(skills):
        axes[0, d].set_title(sk)
        for r in range(len(rows)):
            axes[r, d].set_xscale("symlog", linthresh=100)
    for r, name in enumerate(["held-out acc", "max attn on hop-h clause", "probe: hop-h letter", "probe: hop-h value"]):
        axes[r, 0].set_ylabel(name)
    axes[0, 0].legend(fontsize=7)
    axes[-1, 0].set_xlabel("step (line style = hop h: - 0, -- 1, : 2, -. 3)")
    fig.tight_layout()
    fig.savefig(out / "timelines.png", dpi=110)
    plt.close(fig)

    def med(v):
        v = [np.inf if x is None else x for x in v]
        m = np.median(v)
        return "–" if not np.isfinite(m) else f"{m:.0f}"

    lines = [f"# {exp.name}: when do the pieces of the lookup algorithm form?", "",
             f"Formation step = first checkpoint where attention mass on the hop-h clause >= {args.att_thr} "
             f"(lookup), or probe accuracy at the answer position >= {args.probe_thr} (pointer = which letter hop h "
             "is; value = its value). acc = held-out accuracy >= 0.9. Medians over seeds.", ""]
    lines += ["## clause-level heads (formation = max attention >= att_thr)", "",
              "| policy | def_head (arg -> defining clause) | use_head (lhs -> using clause) |", "|---|---|---|"]
    for p in policies:
        f = [clause_series(pr) for _, pr in runs[p]]
        st = [np.array(pr["steps"]) for _, pr in runs[p]]
        lines.append(f"| {p} | " + " | ".join(med([first(s_, x[k], args.att_thr) for s_, x in zip(st, f)])
                                                for k in ("def_head", "use_head")) + " |")
    lines.append("")
    for d, sk in enumerate(skills):
        cols = ["acc"] + [f"{c}{h}" for h in range(d + 1) for c in ("lookup", "pointer", "value")]
        lines += [f"## {sk}", "", "| policy | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
        for p in policies:
            lines.append(f"| {p} | " + " | ".join(med(table[(p, sk)][c]) for c in cols) + " |")
        lines.append("")
    lines += ["![timelines](timelines.png)"]
    (out / "TIMELINES.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
