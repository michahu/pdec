import argparse
import json
from pathlib import Path

import numpy as np


def profiles(scan, items, drop=("bos",)):
    roles = scan["roles"]
    keep = [k for k, r in enumerate(roles) if r not in drop]
    P = np.array([scan["subsets"][s]["role_mass"] for s in items])[..., keep]
    return P / np.clip(P.sum(-1, keepdims=True), 1e-9, None), [roles[k] for k in keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scan_a")
    ap.add_argument("scan_b")
    ap.add_argument("--heads", required=True, help="heads of model A, e.g. L5H8,L6H4")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--drop", default="bos", help="roles left out of the profile, e.g. bos,rest")
    ap.add_argument("--layer_type", default="all", choices=["all", "full_attention", "linear_attention"],
                    help="filter target model B heads by layer_type (for hybrid Olmicro models)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    A, B = json.load(open(a.scan_a)), json.load(open(a.scan_b))
    ltA = A.get("layer_types") or ["full_attention"] * A["n_layers"]
    ltB = B.get("layer_types") or ["full_attention"] * B["n_layers"]
    hybA = any(t != "full_attention" for t in ltA)
    hybB = any(t != "full_attention" for t in ltB)
    items = [s for s in A["subsets"] if "|" not in s and s in B["subsets"]]
    drop = tuple(a.drop.split(","))
    PA, roles = profiles(A, items, drop)
    PB, _ = profiles(B, items, drop)
    bosA = np.array([[[A["subsets"][s]["role_mass"][l][h][0] for h in range(A["n_heads"])]
                      for l in range(A["n_layers"])] for s in items])
    bosB = np.array([[[B["subsets"][s]["role_mass"][l][h][0] for h in range(B["n_heads"])]
                      for l in range(B["n_layers"])] for s in items])
    LB, HB = B["n_layers"], B["n_heads"]
    out = {"items": items, "roles": roles, "layer_types_a": ltA, "layer_types_b": ltB, "heads": {}}
    short = [s.replace("blimp_", "").replace("sva_", "")[:12] for s in items]
    print(f"{A['model']} -> {B['model']}; items {items}; roles {roles} (dropped {drop})")
    for hd in a.heads.split(","):
        l, h = int(hd[1:].split("H")[0]), int(hd.split("H")[1])
        d = 0.5 * np.abs(PB - PA[:, l, h][:, None, None, :]).sum(-1).mean(0)
        if a.layer_type != "all":
            for lb in range(LB):
                if ltB[lb] != a.layer_type:
                    d[lb, :] = np.inf
        order = np.argsort(d, axis=None)[:a.top]
        fmt = lambda P, bos, ll, hh: "  ".join(
            f"{sh}:" + ",".join(f"{x:.2f}" for x in P[k, ll, hh]) + f"|b{bos[k, ll, hh]:.2f}" for k, sh in enumerate(short))
        tagA = (" [A]" if ltA[l] == "full_attention" else " [G]") if hybA else ""
        print(f"\n{hd}{tagA} (depth {l / max(A['n_layers'] - 1, 1):.2f})  " + fmt(PA, bosA, l, h))
        rows = []
        for flat in order:
            lb, hb = divmod(int(flat), HB)
            if not np.isfinite(d[lb, hb]):
                continue
            tagB = (" [A]" if ltB[lb] == "full_attention" else " [G]") if hybB else ""
            rows.append({"head": f"L{lb}H{hb}", "layer_type": ltB[lb], "depth": round(lb / max(LB - 1, 1), 2),
                         "distance": float(d[lb, hb])})
            print(f"  L{lb}H{hb:<3d}{tagB} d={d[lb, hb]:.3f} depth {lb / max(LB - 1, 1):.2f}  " + fmt(PB, bosB, lb, hb))
        out["heads"][hd] = rows
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
