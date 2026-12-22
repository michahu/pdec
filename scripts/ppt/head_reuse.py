import argparse
import json
import os
from math import comb
from pathlib import Path

import numpy as np

AGREE = ["attend_clause_subject", "attend_latest_subject", "attend_main_subject"]
CONCEPTS = ["prev_token"] + AGREE
SVA = ["imp_sva_simple", "imp_sva_nounpp", "imp_sva_rc"]
ARMS = ["c4_only", "shuff_dyck500_c4"]


def hname(i, H=12):
    return f"L{i // H}H{i % H}"


def hidx(name, H=12):
    l, h = name[1:].split("H")
    return int(l) * H + int(h)


def layer_matched_null(imp, D, rng, n=10000, H=12):
    L = imp.size // H
    counts = np.bincount(np.asarray(D) // H, minlength=L)
    out = np.zeros(n)
    tot = max(imp.sum(), 1e-12)
    for l, c in enumerate(counts):
        if c:
            pick = np.argsort(rng.random((n, H)), 1)[:, :c] + l * H
            out += imp[pick].sum(1)
    return out / tot


def binom_tail(k, n, p):
    return sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(k, n + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("PDEC_PPT_ROOT", "./runs/ppt"))
    ap.add_argument("--recipe", default="release")
    ap.add_argument("--seeds", nargs="+", default=["0", "1", "2", "3407"])
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    root = Path(a.root)
    out = {"top": a.top, "seeds": {}}
    rng = np.random.default_rng(0)
    pooled = {arm: {} for arm in ARMS}
    n_heads_ref = 144
    for s in a.seeds:
        if not all((root / "runs" / a.recipe / arm / f"s{s}" / "heads.npz").exists() for arm in ARMS):
            print(f"skipping seed {s}: heads.npz missing")
            continue
        z = {arm: np.load(root / "runs" / a.recipe / arm / f"s{s}" / "heads.npz") for arm in ARMS}
        sd = z["shuff_dyck500_c4"]
        steps = [int(x) for x in sd["steps"]]
        _, n_layers, H = sd["imp_dyck_shuffle"].shape
        n_heads = n_layers * H
        n_heads_ref = n_heads
        chance = a.top / n_heads
        D = np.argsort(-sd["imp_dyck_shuffle"][0].ravel())[:a.top]
        inD = np.zeros(n_heads, bool)
        inD[D] = True
        meta = json.loads((root / "runs" / a.recipe / "shuff_dyck500_c4" / f"s{s}" / "heads_meta.json").read_text())
        ch = meta["chance"]
        rec = {"D": [hname(i, H) for i in D], "chance": chance, "n_layers": n_layers, "n_heads": H, "steps": {}}
        for k, step in enumerate(steps):
            row = {}
            for arm in ARMS:
                zz = z[arm]
                kk = [int(x) for x in zz["steps"]].index(step)
                imp = np.clip(np.mean([zz[t][kk].ravel() for t in SVA], 0), 0, None)
                qk = zz["qk_cos"][kk].ravel()
                share = imp[inD].sum() / max(imp.sum(), 1e-12)
                null = layer_matched_null(imp, D, rng, H=H)
                r = {"imp_share": float(share), "imp_share_layer_null": float(null.mean()),
                     "imp_share_layer_p": float((null >= share).mean()),
                     "qk_cos_D": float(qk[inD].mean()), "qk_cos_rest": float(qk[~inD].mean())}
                for d in ("unmatched", "partner"):
                    v = zz[f"sd_{d}"][kk].ravel() / ch[f"sd_{d}_base"]
                    r[f"lift_{d}_D"], r[f"lift_{d}_rest"] = float(np.nanmean(v[inD])), float(np.nanmean(v[~inD]))
                f = root / "concept_scan" / a.recipe / arm / f"s{s}" / f"step{step}.json"
                if f.exists():
                    summ = json.loads(f.read_text())["summary"]
                    for c in CONCEPTS:
                        bound = [hidx(t["head"], H) for t in summ[c]["top"] if t["consistent"]]
                        hits = int(inD[bound].sum())
                        r[c] = {"bound": [hname(i, H) for i in bound], "in_D": [hname(i, H) for i in bound if inD[i]]}
                        p = pooled[arm].setdefault(step, {}).setdefault(c, [0, 0])
                        p[0] += hits
                        p[1] += len(bound)
                    agree = sorted({i for c in AGREE for i in (hidx(x, H) for x in r[c]["bound"])})
                    r["agree_union"] = {"n": len(agree), "in_D": int(inD[agree].sum())}
                    p = pooled[arm].setdefault(step, {}).setdefault("agree_union", [0, 0])
                    p[0] += int(inD[agree].sum())
                    p[1] += len(agree)
                row[arm] = r
            rec["steps"][step] = row
        out["seeds"][s] = rec
    out["pooled"] = {arm: {st: {c: {"hits": h, "n": n, "rate": h / max(n, 1),
                                    "p_vs_chance": binom_tail(h, n, a.top / n_heads_ref)} for c, (h, n) in cs.items()}
                           for st, cs in d.items()} for arm, d in pooled.items()}

    present = list(out["seeds"])
    print(f"D = top-{a.top} heads by imp_dyck_shuffle in the Dyck model (stage-2 step 0); chance {a.top / n_heads_ref:.1%}")
    for s, rec in out["seeds"].items():
        print(f"  seed {s}: D = {' '.join(rec['D'])}")
    if present:
        print("\nshare of positive SVA importance carried by D (SD arm | C4-only null), qk_cos D vs rest (SD arm), "
              "unmatched-open lift of D vs the other heads (SD arm | C4-only, same indices)")
        for step in out["seeds"][present[0]]["steps"]:
            cells = []
            for s in present:
                r = out["seeds"][s]["steps"][step]
                sd, c4 = r["shuff_dyck500_c4"], r["c4_only"]
                cells.append(f"{sd['imp_share']:.2f}|{c4['imp_share']:.2f} (layer-matched {sd['imp_share_layer_null']:.2f}, "
                             f"p={sd['imp_share_layer_p']:.3f}) qk {sd['qk_cos_D']:.2f}/{sd['qk_cos_rest']:.2f} "
                             f"lift {sd['lift_unmatched_D']:.1f}/{sd['lift_unmatched_rest']:.1f}|{c4['lift_unmatched_D']:.1f}/{c4['lift_unmatched_rest']:.1f}")
            print(f"  step {step:5d}: " + "   ".join(cells))
    print("\nconcept heads that are in D, pooled over seeds: hits/n (rate, binomial p vs chance)")
    for step in sorted(next(iter(out["pooled"].values()), ())):
        for arm in ARMS:
            cs = out["pooled"][arm].get(step, {})
            print(f"  step {step:5d} {arm:17s} " + "  ".join(
                f"{c.replace('attend_', '')}: {v['hits']}/{v['n']} ({v['rate']:.0%}, p={v['p_vs_chance']:.2g})"
                for c, v in cs.items()))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
