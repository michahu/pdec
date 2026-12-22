import argparse
import functools
import json
from pathlib import Path

import numpy as np
import torch

from pdec import concepts as C
from pdec.harness import Context
from pdec.model_utils import load_model, backbone
from pdec.prune import pair_logits
from pdec.sae import TokenStream, load_saes, mlp_outputs
from pdec.tasks import make_task


def concept_fn(spec):
    name, _, args = spec.partition(":")
    kw = dict(kv.split("=") for kv in args.split(";") if kv)
    return functools.partial(getattr(C, name), **kw) if kw else getattr(C, name)


@torch.no_grad()
def mean_active(model, tok, saes, l, f, batches):
    vals = []
    for ids in batches:
        a = saes[l].encode(mlp_outputs(model, ids, [l])[l])[:, 1:, f]
        vals.append(a[a > 0])
    v = torch.cat(vals)
    return float(v.mean()) if v.numel() else 0.0


@torch.no_grad()
def run(model, tok, saes, batches, edits):
    by_layer = {}
    for (l, f), e in edits.items():
        by_layer.setdefault(l, []).append((f, e))
    tot = {"pair_match": 0.0, "ld": 0.0, "orig_ld": 0.0, "n": 0}
    for ids, labels, valid, alts in batches:
        target = pair_logits(model(ids).logits, labels, alts)
        preds = {}
        for (l, f), e in edits.items():
            if e[0] == "predicate":
                rows = [np.asarray(e[1](Context(ids[b, :int(valid[b].sum())].tolist(), tok)), dtype=float)
                        for b in range(ids.size(0))]
                P = torch.zeros(ids.shape, device=ids.device)
                for b, r in enumerate(rows):
                    P[b, :len(r)] = torch.as_tensor(r, dtype=torch.float32)
                preds[(l, f)] = (P > 0.5).float() * e[2]

        def hook(l):
            def fn(module, inp, out):
                act = saes[l].encode(out)
                d = 0
                for f, e in by_layer[l]:
                    new = preds[(l, f)] if e[0] == "predicate" else torch.zeros_like(act[..., f])
                    delta = (new - act[..., f])
                    delta[:, 0] = 0
                    d = d + delta[..., None] * saes[l].W_dec[:, f] * saes[l].scale
                return out + d
            return fn
        hooks = [backbone(model).layers[l].mlp.register_forward_hook(hook(l)) for l in by_layer]
        try:
            pl = pair_logits(model(ids).logits, labels, alts)
        finally:
            for h in hooks:
                h.remove()
        ld, tld = pl[:, 0] - pl[:, 1], target[:, 0] - target[:, 1]
        tot["pair_match"] += float(((ld > 0) == (tld > 0)).float().sum())
        tot["ld"] += float(ld.sum())
        tot["orig_ld"] += float(tld.sum())
        tot["n"] += ids.size(0)
    return {"pair_match": tot["pair_match"] / tot["n"], "logit_diff_recovered": tot["ld"] / tot["orig_ld"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--bind", action="append", required=True, help='"mlp-L/fN=predicate[:k=v;k=v]"')
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load_model(a.model, a.revision, a.device)
    saes = load_saes(a.sae, model.device)
    corpus = TokenStream(tok, seq_len=64, heldout=True, seed=7)
    cb = [corpus.batch(16, model.device) for _ in range(6)]
    binds = {}
    for spec in a.bind:
        feat, _, pred = spec.partition("=")
        l, f = int(feat.split("/")[0][4:]), int(feat.split("/f")[1])
        binds[(l, f)] = (pred, concept_fn(pred), mean_active(model, tok, saes, l, f, cb))
    res = {"model": a.model, "sae": a.sae, "binds": {f"mlp-{l}/f{f}": {"predicate": p, "mean_active": v}
                                                      for (l, f), (p, _, v) in binds.items()}, "items": {}}
    for t in a.tasks.split(","):
        task = make_task(t, tok, seed=4242, heldout=True, n_context=[0, 3])
        batches = [task.batch(a.batch_size, model.device) for _ in range(a.n_batches)]
        base = run(model, tok, saes, batches, {})
        r = {"base": base}
        for (l, f), (p, fn, v) in binds.items():
            key = f"mlp-{l}/f{f}"
            rep = run(model, tok, saes, batches, {(l, f): ("predicate", fn, v)})
            ko = run(model, tok, saes, batches, {(l, f): ("knockout",)})
            r[key] = {"cost": base["pair_match"] - rep["pair_match"], "ko_cost": base["pair_match"] - ko["pair_match"],
                      "ld_cost": base["logit_diff_recovered"] - rep["logit_diff_recovered"],
                      "ko_ld_cost": base["logit_diff_recovered"] - ko["logit_diff_recovered"]}
        if len(binds) > 1:
            rep = run(model, tok, saes, batches, {k: ("predicate", fn, v) for k, (p, fn, v) in binds.items()})
            ko = run(model, tok, saes, batches, {k: ("knockout",) for k in binds})
            r["all"] = {"cost": base["pair_match"] - rep["pair_match"], "ko_cost": base["pair_match"] - ko["pair_match"],
                        "ld_cost": base["logit_diff_recovered"] - rep["logit_diff_recovered"],
                        "ko_ld_cost": base["logit_diff_recovered"] - ko["logit_diff_recovered"]}
        res["items"][t] = r
        print(f"{t}: " + "  ".join(f"{k}: cost {v['cost']:+.3f} ko {v['ko_cost']:+.3f} (ld {v['ld_cost']:+.3f} / {v['ko_ld_cost']:+.3f})"
                                    for k, v in r.items() if k != "base"), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
