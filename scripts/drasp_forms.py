import argparse
import json
import re
from pathlib import Path


def src(s):
    m = re.match(r"^mlp-(\d+)$", s)
    if m:
        return f"MLP{m.group(1)}"
    m = re.match(r"^attn_output-(\d+)-(\d+)-(.+)$", s)
    if m:
        return f"L{m.group(1)}H{m.group(2)}({src(m.group(3))})"
    return {"wte": "token", "bias": "bias"}.get(s, s)


def form(cfg, l, h):
    terms = cfg[str(l)]["qk"][str(h)]
    vals = [src(v) for v in cfg[str(l)]["v"][str(h)]]
    kinds = {"content key": [], "content query": [], "query x key": [], "positional": []}
    for q, k, part in terms:
        if q == "bias" and k == "bias":
            kinds["positional"].append(part)
        elif q == "bias":
            kinds["content key"].append(f"k={src(k)}/{part}")
        elif k == "bias":
            kinds["content query"].append(f"q={src(q)}/{part}")
        else:
            kinds["query x key"].append(f"q={src(q)},k={src(k)}/{part}")
    key_mlps = sorted({int(x) for t in kinds["content key"] + kinds["query x key"] for x in re.findall(r"k=MLP(\d+)", t)})
    return {"n_terms": len(terms), **kinds, "key_mlps": key_mlps, "values": vals}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--heads", nargs="+", required=True, help="size:LxHy,LxHy (size = 160m / 410m / 1b)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    want = {s.split(":")[0]: s.split(":")[1].split(",") for s in a.heads}
    out = {}
    for r in a.runs:
        run = Path(r)
        cfg_args = json.loads((run / "args.json").read_text())
        size = cfg_args["model"].split("-")[-1]
        cfg = json.loads((run / "stage3.json").read_text())["config_pruned"]
        L = len([k for k in cfg if k != "lm_head"])
        print(f"\n== {size} {cfg_args['task']} ({run.name[:40]})")
        for hd in want.get(size, []):
            l, h = map(int, hd[1:].split("H"))
            if not cfg[str(l)]["v"][str(h)]:
                print(f"  {hd:7s} not in graph")
                out.setdefault(str(run), {})[hd] = None
                continue
            f = form(cfg, l, h)
            out.setdefault(str(run), {})[hd] = f
            print(f"  {hd:7s} depth {l / (L - 1):.2f}  keys read MLPs {f['key_mlps'] or '-'}  | content key: {', '.join(f['content key']) or '-'}"
                  f" | content query: {', '.join(f['content query']) or '-'} | q x k: {', '.join(f['query x key']) or '-'}"
                  f" | positional: {', '.join(f['positional']) or '-'} | values: {', '.join(f['values'][:8])}{' ...' if len(f['values']) > 8 else ''}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
