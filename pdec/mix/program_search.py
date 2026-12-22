from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import torch

from .complexity import description_length_bits
from .score_program import h2
from .skills import make_family

PARITY_TEMPLATE = '''SUPPORT = {support}
FLIP = {flip}


def predict(tokens):
    bits = [int(t) for t in tokens[1:{n1}]]
    skill = tokens[{n1}]
    out = [None] * len(tokens)
    if skill in SUPPORT:
        out[{n1}] = str((sum(bits[i] for i in SUPPORT[skill]) + (skill in FLIP)) % 2)
    return out
'''


def render_parity(fam, choices):
    support = {f"P{j}": sorted(int(b) for b in T) for j, (T, _) in enumerate(choices)}
    flip = sorted(f"P{j}" for j, (_, f) in enumerate(choices) if f)
    return PARITY_TEMPLATE.format(support=json.dumps(support), flip=json.dumps(flip), n1=fam.n + 1)


@torch.no_grad()
def model_answers(model, sets, device):
    out = {}
    for j, (ids, mask) in sets.items():
        x = torch.as_tensor(ids, device=device)
        pred = model(x).logits[:, :-1].argmax(-1).cpu().numpy()
        out[j] = pred[mask[:, 1:]]
    return out


def search_parity(fam, sets, answers):
    U = sorted(set(int(b) for S in fam.supports for b in S))
    V = len(fam.vocab)
    subsets = [()] + [c for r in range(1, len(U) + 1) for c in itertools.combinations(U, r)]
    best_T, stats = [], []
    for j, (ids, _) in sets.items():
        bits = ids[:, 1:1 + fam.n] - fam.id["0"]
        a = answers[j] - fam.id["0"]
        best = None
        for T in subsets:
            x = bits[:, list(T)].sum(1) % 2 if T else np.zeros(len(a), int)
            for flip in (0, 1):
                match = float((((x + flip) % 2) == a).mean())
                cost = (len(T) + 1) * math.log2(fam.n + 1) + flip + len(a) * (h2(1 - match) + (1 - match) * math.log2(V - 1))
                if best is None or cost < best[0]:
                    best = (cost, (T, flip), match)
        best_T.append(best[1])
        stats.append(best[2])
    src = render_parity(fam, best_T)
    n = len(next(iter(answers.values())))
    prelude = PARITY_TEMPLATE.format(support="{}", flip="[]", n1=fam.n + 1)
    d = description_length_bits(src, prelude=prelude)
    bits = d["bits_deflate"]
    resid = sum(n * h2(1 - m) + n * (1 - m) * math.log2(V - 1) for m in stats)
    return {"support": {f"P{j}": list(map(int, T)) for j, (T, _) in enumerate(best_T)},
            "flip": [f"P{j}" for j, (_, f) in enumerate(best_T) if f],
            "match": {fam.skills[j]: m for j, m in enumerate(stats)},
            "true_support": [list(map(int, S)) for S in fam.supports],
            "program_bits": bits, "program_bits_cond": d["bits_cond"], "residual_bits": resid,
            "dl_bits": bits + resid, "dl_bits_cond": d["bits_cond"] + resid}, src


def search_lego(fam, sets, answers):
    from ..harness import load_module
    progs = sorted((Path(__file__).parent / "lego_programs").glob("*.py"))
    prelude = (Path(__file__).parent / "lego_programs" / "_prelude.txt").read_text()
    V = len(fam.vocab)
    n = len(next(iter(answers.values())))
    best = None
    for p in progs:
        mod = load_module(p)
        stats = []
        for j, (ids, _) in sets.items():
            ok = 0
            for b in range(len(ids)):
                toks = [fam.vocab[i] for i in ids[b]]
                out = mod.predict(toks[:-1])
                ok += out[len(toks) - 2] == fam.vocab[answers[j][b]]
            stats.append(ok / len(ids))
        d = description_length_bits(p.read_text(), prelude=prelude)
        bits = d["bits_deflate"]
        resid = sum(n * h2(1 - m) + n * (1 - m) * math.log2(V - 1) for m in stats)
        r = {"program": p.stem, "match": {fam.skills[j]: m for j, m in enumerate(stats)},
             "program_bits": bits, "program_bits_cond": d["bits_cond"], "residual_bits": resid,
             "dl_bits": bits + resid, "dl_bits_cond": d["bits_cond"] + resid}
        if best is None or r["dl_bits"] < best[0]["dl_bits"]:
            best = (r, p.read_text())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    from transformers import GPTNeoXForCausalLM
    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    fam = make_family(cfg["task"], **cfg["task_kwargs"])
    rng = np.random.default_rng(4321)
    skills = range(len(fam.skills))
    if cfg["task"] == "lego" and getattr(fam, "lookup", False):
        skills = range(1, len(fam.skills))
    sets = {j: fam.sample(j, args.n, rng) for j in skills}
    search = {"parity": search_parity, "lego": search_lego}[cfg["task"]]
    ckpts = sorted((run / "ckpt").glob("step*"), key=lambda p: int(re.sub(r"\D", "", p.name)))
    out = {"run": str(run), "steps": [], "best": []}
    src = None
    for c in ckpts:
        model = GPTNeoXForCausalLM.from_pretrained(c).to(args.device).eval()
        r, src = search(fam, sets, model_answers(model, sets, args.device))
        out["steps"].append(int(c.name[4:]))
        out["best"].append(r)
        print(c.name, round(r["dl_bits"]), {k: round(v, 2) for k, v in r["match"].items()},
              r.get("support", r.get("program")), flush=True)
    out["final_source"] = src
    (run / "programs_search.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
