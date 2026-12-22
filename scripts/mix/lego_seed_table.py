import argparse
import glob
import json
import os
from pathlib import Path

ALL = [f"L{l}H{h}" for l in range(6) for h in range(4)]


def roles(d, hd):
    h = d[hd]
    ds = [f"qval@d{k}" for k in range(1, 5) if f"qval@d{k}" in h]

    def avg(key):
        return sum(h[k].get(key, 0.0) for k in ds) / len(ds)

    c_mass = sum(sum(v for kk, v in h[k].items() if kk.startswith("hop0.")) for k in ds) / len(ds)
    return dict(O=avg("hop0.arg"), M=avg("hop0.mod"), C=c_mass, Q=h.get("qval", {}).get("q.qvar", 0.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default=os.environ.get("PDEC_MIX_RUNS", "runs_mix/lego_k5_L6_all30"))
    ap.add_argument("--policies", nargs="+", default=["skillit", "uniform"])
    ap.add_argument("--seeds", nargs="+", default=["s0", "s1", "s2"])
    ap.add_argument("--out", default="results/lego_seed_table.json")
    args = ap.parse_args()

    out = {}
    for p in args.policies:
        for s in args.seeds:
            tl_path = Path(args.runs_root) / p / s / "prune" / "timeline.json"
            if not tl_path.exists():
                continue
            tl = json.loads(tl_path.read_text())
            rows = tl if isinstance(tl, list) else tl.get("rows", tl)
            for r in rows:
                run, st = r["run"], r["step"]
                mp, gp = f"{run}/rolemap_model.json", f"{run}/rolemap_graph.json"
                if not os.path.exists(mp):
                    alt = glob.glob(f"{args.runs_root}/{p}/{s}/prune/step{st}/*/rolemap_model.json")
                    if not alt:
                        continue
                    mp = alt[0]
                mo = json.loads(Path(mp).read_text())
                g = json.loads(Path(gp).read_text()) if os.path.exists(gp) else None
                allm = {hd: roles(mo, hd) for hd in ALL if hd in mo}
                bo = max(allm, key=lambda x: allm[x]["O"])
                bm = max(allm, key=lambda x: allm[x]["M"])
                bc = max(allm, key=lambda x: allm[x]["C"])
                ghe = []
                if g:
                    for hd in ALL:
                        if hd in g:
                            try:
                                rg = roles(g, hd)
                            except Exception:
                                continue
                            if rg["O"] >= 0.3 or rg["M"] >= 0.3:
                                ghe.append((hd, round(rg["O"], 2), round(rg["M"], 2),
                                            round(allm[hd]["O"], 2), round(allm[hd]["M"], 2)))
                m = r.get("metrics", {})
                out[f"{p}/{s}/{st}"] = dict(
                    match=m.get("acc_match_tok"),
                    bestO=(bo, round(allm[bo]["O"], 2)),
                    bestM=(bm, round(allm[bm]["M"], 2)),
                    bestC=(bc, round(allm[bc]["C"], 2)),
                    graph_lookup=ghe,
                )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1))
    for k in sorted(out, key=lambda k: (k.split("/")[1], k.split("/")[0], int(k.split("/")[2]))):
        v = out[k]
        print(k, "match", v["match"] if v["match"] is None else round(v["match"], 3),
              "modelO", v["bestO"], "modelM", v["bestM"], "modelC", v["bestC"],
              "graph(O,M | modelO,M)", v["graph_lookup"])


if __name__ == "__main__":
    main()
