import argparse
import json
from pathlib import Path

DEFAULT_ARMS = ["shuff_dyck500_c4", "rand500_c4", "r_sd500_blocks", "r_sd500_deltanet", "r_sd500_attn", "r_sd500_mlp",
                "r_sd2000_all", "r_sd2000_blocks", "r_nca_blocks", "r_nca_attn", "r_union_mlp", "r_union250_blocks"]
VAL_STEPS = [1000, 4000, 10000]
W = 100


def train_loss(run):
    p = Path(run)
    direct = p / "trainer_state.json"
    if direct.exists():
        hist = json.loads(direct.read_text())["log_history"]
        return {h["step"]: h["loss"] for h in hist if "loss" in h}
    cks = sorted(p.glob("checkpoint-*"), key=lambda c: int(c.name.split("-")[1]))
    if not cks:
        return None
    hist = json.loads((cks[-1] / "trainer_state.json").read_text())["log_history"]
    return {h["step"]: h["loss"] for h in hist if "loss" in h}


def val_loss(run):
    f = Path(run) / "evals.jsonl"
    if not f.exists():
        return {}
    return {r["step"]: r["c4_loss"] for r in map(json.loads, f.read_text().splitlines())}


def smooth(loss, s):
    v = [l for t, l in loss.items() if s - W <= t <= s + W]
    return sum(v) / len(v) if v else None


def compare(base_run, run):
    b, t = train_loss(base_run), train_loss(run)
    out = {}
    if b and t and max(t) >= 10000:
        target = smooth(b, max(b) - W)
        steps = sorted(t)
        reach = next((s for s in steps if s >= W and smooth(t, s) <= target), None)
        common = [s for s in steps if s in b and s >= 9000]
        out.update(train=sum(t[s] - b[s] for s in common) / len(common), reach=reach,
                   saved=(1 - reach / max(b)) if reach else None)
    bv, tv = val_loss(base_run), val_loss(run)
    for s in VAL_STEPS:
        if s in bv and s in tv:
            out[f"val@{s}"] = tv[s] - bv[s]
    return out


def fmt(x, k, mean=False):
    if x is None and mean:
        return "-"
    if x is None:
        return "never" if k == "reach" else "-"
    if k == "reach":
        return f"{x:d}"
    if k == "saved":
        return f"{100 * x:+.1f}%"
    return f"{x:+.4f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--seeds", default="3407,1")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    seeds = a.seeds.split(",")
    keys = [f"val@{s}" for s in VAL_STEPS] + ["train", "reach", "saved"]
    res = {}
    print(f"{'arm':22s} {'seed':>5s} " + " ".join(f"{k:>9s}" for k in keys))
    for arm in a.arms.split(","):
        rows = {}
        for s in seeds:
            run = Path(a.root) / arm / f"s{s}"
            if run.exists():
                rows[s] = compare(Path(a.root) / "c4_only" / f"s{s}", run)
                print(f"{arm:22s} {s:>5s} " + " ".join(f"{fmt(rows[s].get(k), k):>9s}" for k in keys))
        full = [r for r in rows.values() if r]
        if len(full) == len(seeds) and len(seeds) > 1:
            mean = {}
            for k in keys:
                v = [r.get(k) for r in full]
                if k == "reach":
                    continue
                mean[k] = None if any(x is None for x in v) else sum(v) / len(v)
            print(f"{arm:22s} {'mean':>5s} " + " ".join(f"{fmt(mean.get(k), k, True):>9s}" for k in keys))
            rows["mean"] = mean
        res[arm] = rows
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
