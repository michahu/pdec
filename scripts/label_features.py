import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch

from pdec import concepts as C
from pdec.harness import Context
from pdec.model_utils import load_model
from pdec.sae import TokenStream, load_saes, mlp_outputs
from pdec.tasks import make_task


def concept_fn(spec):
    name, _, args = spec.partition(":")
    kw = dict(kv.split("=") for kv in args.split(";") if kv)
    return functools.partial(getattr(C, name), **kw) if kw else getattr(C, name)


@torch.no_grad()
def stats(model, tok, saes, batches, feats, preds):
    layers = sorted({l for l, _ in feats})
    act = {lf: 0 for lf in feats}
    both = {(lf, p): 0 for lf in feats for p in preds}
    npred = {p: 0 for p in preds}
    n = 0
    for ids, valid in batches:
        outs = mlp_outputs(model, ids, layers)
        enc = {l: saes[l].encode(outs[l]) for l in layers}
        for b in range(ids.size(0)):
            T = int(valid[b].sum())
            ctx = Context(ids[b, :T].tolist(), tok)
            pv = {p: np.asarray(fn(ctx), dtype=float)[1:T] > 0.5 for p, fn in preds.items()}
            n += T - 1
            for p in preds:
                npred[p] += int(pv[p].sum())
            for (l, f) in feats:
                on = enc[l][b, 1:T, f].cpu().numpy() > 0
                act[(l, f)] += int(on.sum())
                for p in preds:
                    both[((l, f), p)] += int((on & pv[p]).sum())
    return act, both, npred, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--predicates", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--n_batches", type=int, default=6)
    ap.add_argument("--corpus_batches", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    preds = {p: concept_fn(p) for p in a.predicates.split(",")}
    docs = [json.load(open(f)) for f in a.files]
    cfgs = [json.load(open(Path(d["run"]) / "args.json")) if d.get("run") else
            {"model": d["model"], "revision": d.get("revision"), "task": d["task"], "task_kwargs": d.get("task_kwargs", {})}
            for d in docs]
    model, tok = load_model(cfgs[0]["model"], cfgs[0]["revision"], a.device)
    saes = load_saes(docs[0]["sae"], model.device)
    corpus = TokenStream(tok, seq_len=64, heldout=True, seed=5)
    corpus_batches = [(ids, torch.ones_like(ids, dtype=torch.bool)) for ids in
                      (corpus.batch(16, model.device) for _ in range(a.corpus_batches))]
    out = {"model": cfgs[0]["model"], "sae": docs[0]["sae"], "predicates": list(preds), "runs": {}}
    for d, cfg in zip(docs, cfgs):
        rows = [(int(l), r["feature"], r["attribution"], r["attribution_abs"], r["task_top"][:1])
                for l, L in d["layers"].items() for r in L["features"]]
        total = sum(r[3] for r in rows)
        rows = sorted(rows, key=lambda r: -r[3])[:a.top]
        feats = [(l, f) for l, f, *_ in rows]
        task = make_task(cfg["task"], tok, seed=11, heldout=True, **cfg.get("task_kwargs", {}))
        task_batches = [(b[0], b[2]) for b in (task.batch(16, model.device) for _ in range(a.n_batches))]
        res = {src: stats(model, tok, saes, bs, feats, preds) for src, bs in (("task", task_batches),
                                                                              ("pile", corpus_batches))}
        labelled = []
        for l, f, attr, attr_abs, ex in rows:
            per = {}
            for p in preds:
                s = {}
                for src, (act, both, npred, n) in res.items():
                    bo, ac, pr = both[((l, f), p)], act[(l, f)], npred[p]
                    s[src] = {"jaccard": bo / max(ac + pr - bo, 1), "P(pred|act)": bo / max(ac, 1),
                              "P(act|pred)": bo / max(pr, 1), "active_frac": ac / max(n, 1)}
                per[p] = s
            best = max(per, key=lambda p: min(per[p]["task"]["jaccard"], per[p]["pile"]["jaccard"]))
            labelled.append({"feature": f"mlp-{l}/f{f}", "attribution": attr, "share_of_listed_abs": attr_abs / max(total, 1e-12),
                             "best_predicate": best, "scores": per[best], "all": per, "task_example": ex})
        key = d.get("run") or f"{cfg['model']} full model / {cfg['task']}"
        out["runs"][key] = {"task": cfg["task"], "features": labelled}
        print(f"\n== {cfg['task']}  ({key})")
        print(f"{'feature':14s} {'attr':>7s} {'share':>5s}  {'best predicate':28s} {'P(pred|act) t/p':>15s} {'P(act|pred) t/p':>15s}  example")
        for r in labelled:
            s = r["scores"]
            print(f"{r['feature']:14s} {r['attribution']:+7.3f} {r['share_of_listed_abs']:5.2f}  {r['best_predicate'][:28]:28s} "
                  f"{s['task']['P(pred|act)']:6.2f}/{s['pile']['P(pred|act)']:.2f}   {s['task']['P(act|pred)']:6.2f}/{s['pile']['P(act|pred)']:.2f}  "
                  f"{(r['task_example'][0] if r['task_example'] else '')[:70]}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
