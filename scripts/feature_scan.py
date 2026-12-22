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
def counts(model, tok, saes, batches, concepts):
    F = next(iter(saes.values())).W_dec.size(1)
    dev = model.device
    acc = {c: {l: {"act": torch.zeros(F, device=dev), "both": torch.zeros(F, device=dev)} for l in saes}
           for c in concepts}
    n, n_pred = 0, {c: 0 for c in concepts}
    for ids, valid in batches:
        outs = mlp_outputs(model, ids, list(saes))
        m = valid.clone()
        m[:, 0] = False
        preds = {c: torch.zeros_like(m, dtype=torch.float32) for c in concepts}
        for b in range(ids.size(0)):
            T = int(valid[b].sum())
            ctx = Context(ids[b, :T].tolist(), tok)
            for c, fn in concepts.items():
                preds[c][b, :T] = torch.as_tensor(np.asarray(fn(ctx), dtype=np.float32) > 0.5, dtype=torch.float32)
        n += int(m.sum())
        for l, sae in saes.items():
            on = (sae.encode(outs[l]) > 0)[m].float()
            for c in concepts:
                p = preds[c][m]
                acc[c][l]["act"] += on.sum(0)
                acc[c][l]["both"] += p @ on
        for c in concepts:
            n_pred[c] += int(preds[c][m].sum())
    return acc, n, n_pred


def scores(acc, n, n_pred):
    act, both = acc["act"], acc["both"]
    recall = both / act.clamp_min(1)
    fpr = (n_pred - both) / (n - act).clamp_min(1)
    return {"auc": (1 + recall - fpr) / 2, "recall": recall, "precision": both / max(n_pred, 1),
            "jaccard": both / (act + n_pred - both).clamp_min(1), "active_frac": act / max(n, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--concepts", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--corpus_batches", type=int, default=16)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load_model(a.model, a.revision, a.device)
    saes = load_saes(a.sae, model.device)
    concepts = {c: concept_fn(c) for c in a.concepts.split(",")}
    task_batches = []
    for t in a.tasks.split(","):
        task = make_task(t, tok, seed=99, heldout=True, n_context=[0, 3])
        task_batches += [(b[0], b[2]) for b in (task.batch(a.batch_size, model.device) for _ in range(a.n_batches))]
    corpus = TokenStream(tok, seq_len=64, heldout=True, seed=3)
    corpus_batches = [(ids, torch.ones_like(ids, dtype=torch.bool)) for ids in
                      (corpus.batch(16, model.device) for _ in range(a.corpus_batches))]
    res = {"model": a.model, "sae": a.sae, "tasks": a.tasks.split(","), "concepts": {}}
    per_src = {src: counts(model, tok, saes, bs, concepts) for src, bs in (("task", task_batches),
                                                                            ("corpus", corpus_batches))}
    L = model.config.num_hidden_layers
    for c in concepts:
        sc = {src: {l: scores(acc[c][l], n, n_pred[c]) for l in saes} for src, (acc, n, n_pred) in per_src.items()}
        top = []
        for l in saes:
            worst = torch.minimum(sc["task"][l]["jaccard"], sc["corpus"][l]["jaccard"])
            v, i = worst.topk(a.top)
            for w, f in zip(v.tolist(), i.tolist()):
                top.append({"feature": f"mlp-{l}/f{f}", "depth": round(l / (L - 1), 2), "worst_jaccard": w,
                            **{f"{src}_{k}": float(sc[src][l][k][f]) for src in sc
                               for k in ("auc", "precision", "recall", "jaccard", "active_frac")}})
        top.sort(key=lambda r: -r["worst_jaccard"])
        res["concepts"][c] = {"predicate_frac": {src: per_src[src][2][c] / max(per_src[src][1], 1) for src in per_src},
                              "top": top[:a.top * 4]}
        print(f"\n== {c}: predicate true on {res['concepts'][c]['predicate_frac']['task']:.3f} of task / "
              f"{res['concepts'][c]['predicate_frac']['corpus']:.3f} of Pile positions")
        print(f"{'feature':14s} {'depth':>5s} {'jacc':>6s} {'auc_t':>6s} {'auc_c':>6s} {'prec_t':>6s} {'rec_t':>6s} "
              f"{'prec_c':>6s} {'rec_c':>6s}")
        for r in res["concepts"][c]["top"][:a.top * 2]:
            print(f"{r['feature']:14s} {r['depth']:5.2f} {r['worst_jaccard']:6.3f} {r['task_auc']:6.3f} {r['corpus_auc']:6.3f} "
                  f"{r['task_precision']:6.3f} {r['task_recall']:6.3f} {r['corpus_precision']:6.3f} {r['corpus_recall']:6.3f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
