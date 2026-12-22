import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch

from pdec import concepts as C
from pdec.harness import Context
from pdec.model_utils import load_model, backbone
from pdec.sae import TokenStream, load_saes, mlp_outputs
from pdec.tasks import make_task


def concept_fn(spec):
    name, _, args = spec.partition(":")
    kw = dict(kv.split("=") for kv in args.split(";") if kv)
    return functools.partial(getattr(C, name), **kw) if kw else getattr(C, name)


def attribute(model, saes, layers, l, h, ids, rows):
    feats, hooks = {}, []

    def hook(m):
        def fn(module, inp, out):
            f = saes[m].encode(out).detach().requires_grad_(True)
            feats[m] = f
            rec = saes[m].decode(f)
            rec = torch.cat([out[:, :1], rec[:, 1:]], 1)
            return rec + (out - rec).detach()
        return fn
    for m in layers:
        hooks.append(backbone(model).layers[m].mlp.register_forward_hook(hook(m)))
    try:
        with torch.enable_grad():
            att = model(ids, output_attentions=True).attentions[l][:, h]
            b, i, j = (torch.tensor(x, device=att.device) for x in zip(*rows))
            obj = att[b, i, j].clamp_min(1e-9).log().sum()
            grads = torch.autograd.grad(obj, [feats[m] for m in layers])
    finally:
        for hk in hooks:
            hk.remove()
    attr = {m: (feats[m] * g)[b, j].detach() for m, g in zip(layers, grads)}
    return attr, {m: feats[m].detach() for m in layers}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--head", required=True, help="e.g. L5H8")
    ap.add_argument("--concept", required=True, help="selector concept whose key is the target, e.g. attend_latest_subject")
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--predicates", default="plural_noun,singular_noun,subject_noun")
    ap.add_argument("--n_batches", type=int, default=6)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--corpus_batches", type=int, default=8)
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    l, h = int(a.head[1:].split("H")[0]), int(a.head.split("H")[1])
    model, tok = load_model(a.model, a.revision, a.device)
    saes = load_saes(a.sae, model.device)
    layers = [m for m in sorted(saes) if m < l]
    sel = concept_fn(a.concept)
    preds = {p: concept_fn(p) for p in a.predicates.split(",")}
    F = next(iter(saes.values())).W_dec.size(1)

    per_task = {}
    on_target = {m: torch.zeros(F) for m in layers}
    on_other = {m: torch.zeros(F) for m in layers}
    n_target = n_other = 0
    examples = {}
    for t in a.tasks.split(","):
        task = make_task(t, tok, seed=99, heldout=True, n_context=[0, 3])
        tot = {m: torch.zeros(F) for m in layers}
        n = 0
        for _ in range(a.n_batches):
            ids, labels, valid, _ = task.batch(a.batch_size, model.device)
            rows, others = [], []
            for b in range(ids.size(0)):
                T = int(valid[b].sum())
                i = T - 2
                ctx = Context(ids[b, :T].tolist(), tok)
                S = np.asarray(sel(ctx), dtype=float)[i]
                if S.max() <= 0:
                    continue
                j = int(S.argmax())
                rows.append((b, i, j))
                s0 = C._sentence_start(ctx.tokens, i)
                others += [(b, k) for k in range(s0, i + 1) if k != j and C._is_nominal(ctx.tokens, k)]
            if not rows:
                continue
            attr, feats = attribute(model, saes, layers, l, h, ids, rows)
            for m in layers:
                tot[m] += attr[m].sum(0).cpu()
                on_target[m] += (feats[m][[r[0] for r in rows], [r[2] for r in rows]] > 0).float().sum(0).cpu()
                if others:
                    on_other[m] += (feats[m][[o[0] for o in others], [o[1] for o in others]] > 0).float().sum(0).cpu()
            for b, i, j in rows[:2]:
                examples.setdefault(t, []).append(tok.decode(ids[b, max(1, j - 6):j].tolist()) + "[[" +
                                                  tok.decode([int(ids[b, j])]) + "]]" + tok.decode(ids[b, j + 1:i + 1].tolist()))
            n += len(rows)
            n_target += len(rows)
            n_other += len(others)
        per_task[t] = {m: tot[m] / max(n, 1) for m in layers}
        print(f"{t}: {n} rows", flush=True)

    mean = {m: sum(per_task[t][m] for t in per_task) / len(per_task) for m in layers}
    flat = sorted(((float(mean[m][f]), m, f) for m in layers for f in torch.topk(mean[m].abs(), a.top).indices.tolist()),
                  key=lambda x: -abs(x[0]))[:a.top]
    total_abs = sum(float(mean[m].abs().sum()) for m in layers)

    corpus = TokenStream(tok, seq_len=64, heldout=True, seed=3)
    top_layers = sorted({m for _, m, _ in flat})
    acts = {(m, f): [] for _, m, f in flat}
    predv = {p: [] for p in preds}
    ctxs = {(m, f): [] for _, m, f in flat}
    for _ in range(a.corpus_batches):
        ids = corpus.batch(16, model.device)
        outs = mlp_outputs(model, ids, top_layers)
        with torch.no_grad():
            enc = {m: saes[m].encode(outs[m]) for m in top_layers}
        for b in range(ids.size(0)):
            ctx = Context(ids[b].tolist(), tok)
            for p, fn in preds.items():
                predv[p].append(np.asarray(fn(ctx), dtype=float)[1:])
            for _, m, f in flat:
                v = enc[m][b, 1:, f].cpu().numpy()
                acts[(m, f)].append(v)
                for k in np.argsort(-v)[:1]:
                    if v[k] > 0:
                        ctxs[(m, f)].append((float(v[k]), tok.decode(ids[b, max(1, k - 5):k + 1].tolist()) + "[[" +
                                             tok.decode([int(ids[b, k + 1])]) + "]]"))
    predv = {p: np.concatenate(v) > 0.5 for p, v in predv.items()}
    rows_out = []
    for val, m, f in flat:
        on = np.concatenate(acts[(m, f)]) > 0
        pr = {p: {"P(active|pred)": float((on & v).sum() / max(v.sum(), 1)),
                  "P(pred|active)": float((on & v).sum() / max(on.sum(), 1))} for p, v in predv.items()}
        rows_out.append({"feature": f"mlp-{m}/f{f}", "mean_attr": val, "share_of_abs": abs(val) / max(total_abs, 1e-12),
                         "per_task": {t: float(per_task[t][m][f]) for t in per_task},
                         "active_on_target": float(on_target[m][f] / max(n_target, 1)),
                         "active_on_other_nouns": float(on_other[m][f] / max(n_other, 1)),
                         "pile_active_frac": float(on.mean()), "pile_predicates": pr,
                         "pile_top": [c for _, c in sorted(ctxs[(m, f)], reverse=True)[:4]]})
    res = {"model": a.model, "head": a.head, "concept": a.concept, "tasks": list(per_task), "layers": layers,
           "examples": examples, "total_abs_attr": total_abs,
           "abs_attr_by_layer": {m: float(mean[m].abs().sum()) for m in layers}, "top": rows_out}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\n{a.model} {a.head} -> key of {a.concept}; |attr| by layer: " +
          ", ".join(f"mlp-{m} {v / max(total_abs, 1e-12):.2f}" for m, v in res["abs_attr_by_layer"].items()))
    print(f"{'feature':14s} {'attr':>7s} {'share':>5s} {'@tgt':>5s} {'@oth':>5s}  " +
          "  ".join(f"{p[:12]:>12s}" for p in preds) + "   per task / Pile context")
    for r in rows_out:
        print(f"{r['feature']:14s} {r['mean_attr']:+7.3f} {r['share_of_abs']:5.2f} {r['active_on_target']:5.2f} "
              f"{r['active_on_other_nouns']:5.2f}  " + "  ".join(
                  f"{r['pile_predicates'][p]['P(active|pred)']:.2f}/{r['pile_predicates'][p]['P(pred|active)']:.2f}"
                  .rjust(12) for p in preds) + "   " + " ".join(f"{v:+.2f}" for v in r["per_task"].values()) +
              "  " + (r["pile_top"][0] if r["pile_top"] else ""))


if __name__ == "__main__":
    main()
