from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .complexity import description_length_bits
from .skills import make_family


def h2(p):
    return 0.0 if p <= 0 or p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def load_program(path):
    from ..harness import load_module
    return load_module(path)


@torch.no_grad()
def score(model, fam, mod, skill, ids, mask):
    dev = next(model.parameters()).device
    x = torch.as_tensor(ids, device=dev)
    pred = model(x).logits.argmax(-1).cpu().numpy()
    m = mask[:, 1:]
    model_ans = pred[:, :-1][m]
    true_ans = ids[:, 1:][m]
    rows_b, pos = np.nonzero(m)
    match = task = 0
    cache = {}
    for idx, (b, p) in enumerate(zip(rows_b, pos)):
        if b not in cache:
            toks = [fam.vocab[i] for i in ids[b]]
            cache[b] = mod.predict(toks[:-1])
        out = cache[b]
        got = out[p] if p < len(out) else None
        match += got == fam.vocab[model_ans[idx]]
        task += got == fam.vocab[true_ans[idx]]
    n = max(len(rows_b), 1)
    return {"match": match / n, "task": task / n, "model_task": float((model_ans == true_ans).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--programs", nargs="+", required=True)
    ap.add_argument("--steps", default="last", help="'last', 'all', or comma-separated steps")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from transformers import GPTNeoXForCausalLM
    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    fam = make_family(cfg["task"], **cfg["task_kwargs"])
    rng = np.random.default_rng(777)
    sets = {k: fam.sample(k, args.n, rng) for k in range(len(fam.skills))}
    ckpts = sorted((run / "ckpt").glob("step*"), key=lambda p: int(re.sub(r"\D", "", p.name)))
    if args.steps == "last":
        ckpts = ckpts[-1:]
    elif args.steps != "all":
        want = {int(s) for s in args.steps.split(",")}
        ckpts = [c for c in ckpts if int(c.name[4:]) in want]
    progs = {Path(p).stem: (load_program(p), description_length_bits(Path(p).read_text())["bits_deflate"])
             for p in args.programs}
    V = len(fam.vocab)
    out = {"run": str(run), "programs": {k: v[1] for k, v in progs.items()}, "ckpts": {}}
    for c in ckpts:
        model = GPTNeoXForCausalLM.from_pretrained(c).to(args.device).eval()
        res = {}
        for name, (mod, bits) in progs.items():
            res[name] = {}
            for k, sk in enumerate(fam.skills):
                r = score(model, fam, mod, k, *sets[k])
                n, wrong = args.n, round((1 - r["match"]) * args.n)
                r["dl_bits"] = bits + n * h2(1 - r["match"]) + wrong * math.log2(V - 1)
                res[name][sk] = r
        out["ckpts"][c.name] = res
        best = {sk: min(res, key=lambda p: res[p][sk]["dl_bits"]) for sk in fam.skills}
        print(c.name, " ".join(f"{sk}:{best[sk]}({res[best[sk]][sk]['match']:.2f})" for sk in fam.skills), flush=True)
    dest = run / "programs.json"
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps({p: {sk: round(v["match"], 3) for sk, v in r.items()}
                      for p, r in out["ckpts"][ckpts[-1].name].items()}, indent=1))


if __name__ == "__main__":
    main()
