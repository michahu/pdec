from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .graph import config_from_json, count_edges, layer_keys


def step_of(revision):
    rev = revision or "step143000"
    m = re.search(r"step(\d+)", rev)
    if m:
        return int(m.group(1))
    m = re.search(r"(\d+)", rev)
    return int(m.group(1)) if m else -1


def _rev_sort_key(revision):
    rev = revision or "step143000"
    if rev == "main":
        return (4, 0)
    ms = re.search(r"stage(\d+)-step(\d+)", rev)
    if ms:
        return (int(ms.group(1)), int(ms.group(2)))
    return (0, step_of(rev))


def heads_in(config):
    return [f"L{l}H{h}" for l in layer_keys(config) for h in sorted(config[l]["v"]) if config[l]["v"][h]]


def select_run(rev_dir: Path, threshold: float, metric="auto"):
    runs = [p for p in rev_dir.iterdir() if p.is_dir()]
    stage = max((s for s in (1, 2, 3) for p in runs if (p / f"stage{s}.json").exists()), default=None)
    cands = []
    for run in sorted(p for p in runs if stage and (p / f"stage{stage}.json").exists()):
        meta = json.loads((run / f"stage{stage}.json").read_text())
        cfg = config_from_json(meta["config_pruned"])
        cands.append(dict(run=str(run), stage=stage, metrics=meta["metrics"], edges=count_edges(cfg, stage),
                          heads=heads_in(cfg), mlps=[f"mlp-{l}" for l in layer_keys(cfg) if cfg[l]["mlp"]]))
    if not cands:
        return None, []
    if metric == "auto":
        metric = "pair_match" if "pair_match" in cands[0]["metrics"] else "acc_match_tok"
    ok = [c for c in cands if c["metrics"].get(metric, 0) >= threshold]
    best = min(ok, key=lambda c: c["edges"]) if ok else max(cands, key=lambda c: c["metrics"].get(metric, 0))
    best["meets_threshold"] = bool(ok)
    return best, cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--metric", default="auto", help="auto: pair_match for minimal-pair tasks, else acc_match_tok")
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for rev_dir in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: _rev_sort_key(p.name)):
        best, cands = select_run(rev_dir, args.threshold, args.metric)
        if best is None:
            continue
        run = Path(best["run"])
        harness = run / "semantics" / "harness_results.json"
        row = {"revision": rev_dir.name, "step": step_of(rev_dir.name), "n_runs": len(cands), **best,
               "program_drasp": (run / "extract" / "program_drasp.py").exists(),
               "program_py": (run / "semantics" / "program.py").exists(),
               "harness": json.loads(harness.read_text()) if harness.exists() else None}
        rows.append(row)
    (root / "timeline.json").write_text(json.dumps(rows, indent=1))
    pair = any("pair_match" in r["metrics"] for r in rows)
    metric = args.metric if args.metric != "auto" else ("pair_match" if pair else "acc_match_tok")
    acc = "orig_pair_acc" if pair else "orig_acc_task_tok"
    md = [f"| step | runs | stage | edges | {metric} | {acc} | heads | mlps | extracted | program.py | program match |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        hp = (r["harness"] or {}).get("program", {})
        prog = hp.get("match_tok", hp.get("match"))
        heads = " ".join(r["heads"]) if len(r["heads"]) <= 40 else f"{len(r['heads'])} heads"
        md.append(f"| {r['step']} | {r['n_runs']} | {r['stage']} | {r['edges']} | {r['metrics'].get(metric, 0):.3f}"
                  f"{'' if r['meets_threshold'] else ' (below thr)'} | {r['metrics'].get(acc, 0):.3f} | "
                  f"{heads} | {' '.join(r['mlps'])} | {'y' if r['program_drasp'] else ''} | "
                  f"{'y' if r['program_py'] else ''} | {'' if prog is None else f'{prog:.3f}'} |")
    (root / "TIMELINE.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
