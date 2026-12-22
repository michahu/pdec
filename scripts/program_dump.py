from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pdec.harness import load_graph, load_module
from pdec.model_utils import load_model
from pdec.prune import pair_logits
from pdec.tasks import make_task


def top_keys(row, k=4):
    idx = np.argsort(-row)[:k]
    return [[int(j), round(float(row[j]), 3)] for j in idx if row[j] > 0.02]


@torch.no_grad()
def dump(run, heads, n_batches, bz, split, device):
    cfg = json.loads((Path(run) / "args.json").read_text())
    model, tok = load_model(cfg["model"], cfg["revision"], device)
    task = make_task(cfg["task"], tok, seed=4242 if split == "heldout" else 0, heldout=split == "heldout",
                     objective=cfg.get("objective"), **cfg["task_kwargs"])
    gm, gp, masks_fn, stage = load_graph(run, model, task, "run")
    hl = [(int(h[1:].split("H")[0]), int(h.split("H")[1])) for h in heads]
    rows = []
    for _ in range(n_batches):
        input_ids, labels, valid, alts = task.batch(bz, device)
        out = model(input_ids, output_attentions=bool(hl))
        rec = {"_want": {"probs"}} if hl else None
        glog = gm(input_ids, masks_fn(input_ids.size(0)), gp, record=rec)
        sel = labels[:, 1:] != -100
        if alts is not None:
            ldm = pair_logits(out.logits, labels, alts)
            ldg = pair_logits(glog, labels, alts)
            ldm, ldg = (ldm[:, 0] - ldm[:, 1]).tolist(), (ldg[:, 0] - ldg[:, 1]).tolist()
            good, bad = labels[:, 1:][sel].tolist(), alts[:, 1:][sel].tolist()
        pm, pg = out.logits.argmax(-1), glog.argmax(-1)
        for b in range(input_ids.size(0)):
            T = int(valid[b].sum())
            ids = input_ids[b, :T].tolist()
            r = {"tokens": [tok.decode([t]) for t in ids]}
            pos = [t for t in range(T - 1) if sel[b, t]]
            if alts is not None:
                r["tokens"] = r["tokens"][:-1]
                r.update(good=tok.decode([good[b]]), bad=tok.decode([bad[b]]), ld_model=ldm[b], ld_graph=ldg[b])
            else:
                r["scored"] = [{"t": t, "model": tok.decode([int(pm[b, t])]), "graph": tok.decode([int(pg[b, t])]),
                                "true": tok.decode([int(labels[b, t + 1])])} for t in pos]
            if hl:
                r["attn"] = {}
                for (l, h), name in zip(hl, heads):
                    G = rec[("probs", l)][b, h] if ("probs", l) in rec else None
                    M = out.attentions[l][b, h].float()
                    r["attn"][name] = {str(t): {"graph": None if G is None else top_keys(G[t, :T].cpu().numpy()),
                                                "model": top_keys(M[t, :T].cpu().numpy())} for t in pos}
            rows.append(r)
    return {"run": str(run), "task": cfg["task"], "split": split, "stage": stage, "heads": heads, "rows": rows}


def score(rows, mod):
    if "ld_model" in rows[0]:
        n = len(rows)
        res = {"n": n}
        ans = [(r, mod.choose(r["tokens"], tuple(sorted((r["good"], r["bad"]))))) for r in rows]
        for who in ("model", "graph"):
            ok = [c is not None and (c == r["good"]) == (r[f"ld_{who}"] > 0) for r, (c, _) in ans]
            res[f"match_{who}"] = sum(ok) / n
            err = [o for o, (r, _) in zip(ok, ans) if r[f"ld_{who}"] <= 0]
            res[f"match_on_{who}_errors"] = sum(err) / len(err) if err else None
            res[f"n_{who}_errors"] = len(err)
            signed = np.array([0.0 if c is None else (abs(cf) if c == r["good"] else -abs(cf)) for r, (c, cf) in ans])
            y = np.array([r[f"ld_{who}"] for r in rows])
            res[f"logit_diff_corr_{who}"] = float(np.corrcoef(signed, y)[0, 1]) if signed.std() > 0 else None
        res["coverage"] = sum(c is not None for _, (c, _) in ans) / n
        res["graph_vs_model"] = sum((r["ld_graph"] > 0) == (r["ld_model"] > 0) for r in rows) / n
        res["oracle_grammar_vs_model"] = sum(r["ld_model"] > 0 for r in rows) / n
        return res
    m = g = n = 0
    for r in rows:
        out = mod.predict(r["tokens"])
        for s in r["scored"]:
            got = out[s["t"]] if s["t"] < len(out) else None
            m += got == s["model"]
            g += got == s["graph"]
            n += 1
    gm_ = sum(s["graph"] == s["model"] for r in rows for s in r["scored"])
    return {"n": n, "match_model": m / n, "match_graph": g / n, "graph_vs_model": gm_ / n}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--heads", default="")
    ap.add_argument("--n_batches", type=int, default=32)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--split", default="heldout", choices=["heldout", "train"])
    ap.add_argument("--program", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    heads = [h for h in args.heads.split(",") if h]
    d = dump(args.run, heads, args.n_batches, args.batch_size, args.split, args.device)
    if args.program:
        d["program_score"] = score(d["rows"], load_module(args.program))
        print(json.dumps(d["program_score"], indent=1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(d))
    print("wrote", args.out, len(d["rows"]), "rows")


if __name__ == "__main__":
    main()
