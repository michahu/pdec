from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import pdec.mix.lego_rolemap as R

STEPS = [0, 267, 494, 915, 1694, 2554, 3136, 3851, 4728, 5806]
ALL = [f"L{l}H{h}" for l in range(6) for h in range(4)]
DEFAULT_TMPL = {
    "task": "synth",
    "task_kwargs": {"family": "lego", "family_kwargs": {"k": 5, "chains": 1}},
    "objective": None,
}


def head_c(mo: dict, hd: str) -> float:
    h = mo[hd]
    ds = [f"qval@d{k}" for k in range(1, 5) if f"qval@d{k}" in h]
    if not ds:
        return 0.0
    return sum(sum(v for kk, v in h[k].items() if kk.startswith("hop0.")) for k in ds) / len(ds)


def bestC(mo: dict) -> tuple[str, float]:
    cs = {hd: head_c(mo, hd) for hd in ALL if hd in mo}
    if not cs:
        cs = {hd: head_c(mo, hd) for hd in mo}
    b = max(cs, key=cs.get)
    return b, round(cs[b], 2)


def sum_l3_c(mo: dict) -> float:
    l3 = [hd for hd in mo if hd.startswith("L3H")]
    return float(sum(head_c(mo, hd) for hd in l3))


def attn_metrics(mo: dict) -> dict:
    cs = {hd: head_c(mo, hd) for hd in ALL if hd in mo}
    if not cs:
        cs = {hd: head_c(mo, hd) for hd in mo}
    b = max(cs, key=cs.get)
    l3_heads = {hd: round(cs[hd], 4) for hd in sorted(cs) if hd.startswith("L3H")}
    return {
        "best_head": b,
        "best_c": round(float(cs[b]), 4),
        "sum_l3_c": round(float(sum(cs[hd] for hd in l3_heads)), 4),
        "l3_heads": l3_heads,
    }


def crossing_step(series: list[tuple[int, float]], cutoff: float) -> int | None:
    for st, val in sorted(series):
        if val >= cutoff:
            return int(st)
    return None


def sign_test_exact(n_a: int, n_b: int) -> dict:
    n = n_a + n_b
    if n == 0:
        return {"n_a_earlier": 0, "n_b_earlier": 0, "n_informative": 0, "p_one_sided": 1.0, "p_two_sided": 1.0}
    log2 = math.log(2.0)

    def _bin_tail(k_hi: int) -> float:
        terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * log2 for j in range(k_hi + 1)]
        m = max(terms)
        return float(math.exp(m) * sum(math.exp(t - m) for t in terms))

    p_one = min(1.0, _bin_tail(n - n_a))
    p_two = min(1.0, 2.0 * _bin_tail(min(n_a, n_b)))
    return {
        "n_a_earlier": int(n_a),
        "n_b_earlier": int(n_b),
        "n_informative": int(n),
        "p_one_sided": p_one,
        "p_two_sided": p_two,
    }


def compare_crossings(curves: dict, policies: list[str], seeds: list[str], cutoffs: list[float]) -> dict:
    out = {}
    for metric in ("best_c", "sum_l3_c"):
        out[metric] = {}
        for c in cutoffs:
            ck = f"{c:.2f}"
            per_seed = {}
            for s in seeds:
                per_seed[s] = {}
                for p in policies:
                    pts = [(st, m[metric]) for st, m in sorted(curves.get(p, {}).get(s, {}).items())]
                    per_seed[s][p] = crossing_step(pts, c)
            entry = {"per_seed": per_seed}
            if len(policies) >= 2:
                pa, pb = policies[0], policies[1]
                n_a = n_b = n_ties = 0
                for s in seeds:
                    ta, tb = per_seed[s][pa], per_seed[s][pb]
                    if ta == tb:
                        n_ties += 1
                    elif ta is not None and (tb is None or ta < tb):
                        n_a += 1
                    else:
                        n_b += 1
                entry["paired_sign_test"] = {
                    "pair": f"{pa}_vs_{pb}",
                    "n_ties": n_ties,
                    **sign_test_exact(n_a, n_b),
                }
            out[metric][ck] = entry
    return out


def _normalize_seed(s: str) -> str:
    s = s.strip()
    return s if s.startswith("s") else f"s{s}"


def _discover_steps(run_dir: Path) -> list[int]:
    ckpt_dir = run_dir / "ckpt"
    if not ckpt_dir.exists():
        return list(STEPS)
    found = []
    for p in ckpt_dir.iterdir():
        if p.is_dir() and p.name.startswith("step") and p.name[4:].isdigit():
            found.append(int(p.name[4:]))
    return sorted(found) if found else list(STEPS)


def _find_template(base: Path, run_rel: str) -> dict:
    for pattern in ((base / run_rel / "prune").glob("step*/c*/args.json"),
                    base.glob("*/*/prune/step*/c*/args.json")):
        hit = next(pattern, None)
        if hit is not None:
            return json.loads(hit.read_text())
    return dict(DEFAULT_TMPL)


def _run_one(base: Path, run_rel: str, steps: list[int], device: str) -> dict[int, dict]:
    tmpl = _find_template(base, run_rel)
    per_step = {}
    for st in steps:
        d = base / run_rel / "attn_early" / f"step{st}"
        out = d / "rolemap_model.json"
        if not out.exists():
            ckpt = base / run_rel / "ckpt" / f"step{st}"
            if not ckpt.exists():
                continue
            d.mkdir(parents=True, exist_ok=True)
            (d / "args.json").write_text(json.dumps({**tmpl, "model": str(ckpt)}, indent=1))
            out.write_text(json.dumps(R.rolemap(str(d), "model", device=device), indent=1))
        mo = json.loads(out.read_text())
        m = attn_metrics(mo)
        per_step[st] = m
        print(f"{run_rel} step={st} bestC=({m['best_head']}, {m['best_c']:.3f}) sumL3={m['sum_l3_c']:.3f}", flush=True)
    return per_step


def main():
    ap = argparse.ArgumentParser(description="Compute LEGO original-model own-clause attention across checkpoints & seeds.")
    ap.add_argument("run", nargs="?", default=None,
                    help="optional single <policy>/<seed> (e.g. skillit/s0); omit to run --policies x --seeds")
    ap.add_argument("--runs-root", default=os.environ.get("PDEC_MIX_RUNS", "runs_mix/lego_k5_L6_all30"))
    ap.add_argument("--policies", default="skillit,uniform", help="comma-separated policies when `run` is omitted")
    ap.add_argument("--seeds", default="0,1,2,3,4,5,6,7,8,9",
                    help="comma-separated seeds (default: all 10 seeds 0..9)")
    ap.add_argument("--steps", nargs="*", type=int, default=None,
                    help="explicit checkpoint steps; default: all ckpt/step* in multi-seed mode, else STEPS")
    ap.add_argument("--all-steps", action="store_true", help="discover all ckpt/step* even for a single run")
    ap.add_argument("--cutoffs", default="0.40,0.45,0.50", help="comma-separated own-clause attention cutoffs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None, help="optional path to write JSON summary")
    args = ap.parse_args()

    R.load_graph = lambda *a, **k: (None, None, None, None)
    base = Path(args.runs_root)
    cutoffs = [float(x) for x in args.cutoffs.split(",") if x.strip()]

    if args.run:
        steps = args.steps or (_discover_steps(base / args.run) if args.all_steps else STEPS)
        per_step = _run_one(base, args.run, steps, args.device)
        if args.out:
            summary = {"run": args.run, "steps": per_step,
                       "crossings": {m: {f"{c:.2f}": crossing_step([(st, v[m]) for st, v in per_step.items()], c)
                                         for c in cutoffs} for m in ("best_c", "sum_l3_c")}}
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(summary, indent=1) + "\n")
        return

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    seeds = [_normalize_seed(s) for s in args.seeds.split(",") if s.strip()]
    curves = {p: {} for p in policies}
    for s in seeds:
        for p in policies:
            run_rel = f"{p}/{s}"
            steps = args.steps or _discover_steps(base / run_rel)
            curves[p][s] = _run_one(base, run_rel, steps, args.device)

    crossings = compare_crossings(curves, policies, seeds, cutoffs)
    for metric in ("best_c", "sum_l3_c"):
        print(f"\n=== Crossing steps ({metric}) ===")
        for ck, entry in crossings[metric].items():
            st = entry.get("paired_sign_test")
            p_str = (f" | {st['pair']}: {st['n_a_earlier']}/{st['n_informative']} earlier "
                     f"(ties {st['n_ties']}), sign-test p_two={st['p_two_sided']:.4g}, p_one={st['p_one_sided']:.4g}"
                     if st else "")
            print(f"cutoff {ck}{p_str}")
            for s in seeds:
                vals = "  ".join(f"{p}={entry['per_seed'][s][p]}" for p in policies)
                print(f"  {s}: {vals}")

    if args.out:
        out_obj = {"runs_root": str(base), "policies": policies, "seeds": seeds, "cutoffs": cutoffs,
                   "curves": curves, "crossings": crossings}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out_obj, indent=1) + "\n")


if __name__ == "__main__":
    main()
