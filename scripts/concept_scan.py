import argparse
import functools
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from pdec import concepts as C
from pdec.harness import WEIGHTS, Context
from pdec.model_utils import layer_types, load_model
from pdec.tasks import make_task

REFLEXIVES = {"himself", "herself", "itself", "themselves"}
DEMONSTRATIVES = {"this", "that", "these", "those"}
ROLES = ["bos", "main_subj", "rc_subj", "self", "prev", "other_nouns", "rest"]


def _word_start(tokens, k):
    while k > 1 and tokens[k][:1].isalpha() and tokens[k - 1].strip().isalpha():
        k -= 1
    return k


def roles(tokens, i):
    main = C._clause_subject(tokens, i, embedded=False)
    latest = C._latest_subject(tokens, i)
    s = C._sentence_start(tokens, i)
    r, used = {}, set()
    for name, ks in (("bos", {0}), ("main_subj", {main} - {None}), ("rc_subj", {latest} - {None, main}),
                     ("self", {i}), ("prev", {i - 1} if i > 1 else set()),
                     ("other_nouns", {e for k in range(s, i + 1)
                                      if C._is_noun(tokens, k) and (e := C._word_end(tokens, k)) <= i})):
        r[name] = {min(k, i) for k in ks} - used
        used |= r[name]
    return r


def concept_fn(spec):
    name, _, args = spec.partition(":")
    kw = dict(kv.split("=") for kv in args.split(";") if kv)
    return functools.partial(getattr(C, name), **kw) if kw else getattr(C, name)


def conditions(tokens, i, good):
    g = good.strip()
    if g in REFLEXIVES:
        return {"number": g, "attractor": "none"}
    if tokens[i].strip().lower() in DEMONSTRATIVES and C._noun_number(good):
        return {"number": "pl" if C._noun_number(good) > 0 else "sg", "attractor": "none"}
    ctrl = C._clause_subject(tokens, i, embedded=True)
    if ctrl is None:
        return {"number": "?", "attractor": "none"}
    c0 = _word_start(tokens, ctrl)
    n_ctrl = C._noun_number(tokens, c0)
    s = C._sentence_start(tokens, i)
    others = [k for k in range(s, i + 1)
              if not c0 <= k <= ctrl and C._is_noun(tokens, k) and C._word_end(tokens, k) <= i]
    att = "none" if not others else ("congruent" if all(C._noun_number(tokens, k) == n_ctrl for k in others)
                                     else "incongruent")
    return {"number": {1: "pl", -1: "sg"}.get(n_ctrl, "?"), "attractor": att}


@torch.no_grad()
def collect(model, tok, task, n_batches, bz, concepts):
    dev = model.device
    P, S, M, conds, rows, R = [], {c: [] for c in concepts}, [], [], [], []
    for _ in range(n_batches):
        ids, labels, valid, _ = task.batch(bz, dev)
        att = torch.stack(model(ids, output_attentions=True).attentions)
        for b in range(ids.size(0)):
            T = int(valid[b].sum())
            i = T - 2
            ctx = Context(ids[b, :T].tolist(), tok)
            P.append(att[:, b, :, i, :])
            for c, fn in concepts.items():
                S[c].append(torch.as_tensor(np.asarray(fn(ctx), dtype=np.float32)[i]))
            m = torch.zeros(ids.size(1), dtype=torch.bool)
            m[:i + 1] = True
            M.append(m)
            conds.append(conditions(ctx.tokens, i, ctx.tokens[T - 1]))
            rr = roles(ctx.tokens, i)
            pr = att[:, b, :, i, :T].float()
            cols = [pr[..., sorted(rr[k])].sum(-1) for k in ROLES[:-1]]
            R.append(torch.stack(cols + [1 - sum(cols)], -1).cpu())
            if len(rows) < 4:
                rows.append("".join(ctx.tokens[1:i + 1])[-90:])
    Tm = max(p.size(-1) for p in P)
    pad = lambda x, v=0: torch.nn.functional.pad(x, (0, Tm - x.size(-1)), value=v)
    P = torch.stack([pad(p) for p in P], 2).float()
    S = {c: torch.stack([pad(s) for s in v]).to(dev) for c, v in S.items()}
    M = torch.stack([pad(m, False) for m in M]).to(dev)
    return P, S, M, conds, rows, torch.stack(R, 2)


def fit_grid(P, S_c, M):
    bos = torch.zeros_like(S_c)
    bos[:, 0] = 1.0
    logP = P.clamp_min(1e-12).log()
    kls, ious = [], []
    for w, wb in itertools.product(WEIGHTS, WEIGHTS):
        logQ = (w * S_c + wb * bos).masked_fill(~M, float("-inf")).log_softmax(-1)
        Q = logQ.exp()
        kls.append((P * (logP - logQ.clamp_min(-1e4))).sum(-1))
        ious.append(torch.minimum(P, Q).sum(-1) / torch.maximum(P, Q).sum(-1))
    return torch.stack(kls), torch.stack(ious)


def scan(P, S, M, rows_mask):
    out = {}
    grid = list(itertools.product(WEIGHTS, WEIGHTS))
    for c, S_c in S.items():
        tgt = (S_c > 0) & M
        mass = (P * tgt).sum(-1)[..., rows_mask].mean(-1)
        kl, iou = fit_grid(P[..., rows_mask, :], S_c[rows_mask], M[rows_mask])
        kl, iou = kl.mean(-1), iou.mean(-1)
        best = kl.argmin(0)
        w = torch.tensor([grid[g][0] for g in range(len(grid))], device=P.device)[best]
        wb = torch.tensor([grid[g][1] for g in range(len(grid))], device=P.device)[best]
        out[c] = {"mass": mass, "w": w, "w_bos": wb, "iou": iou.gather(0, best[None])[0],
                  "has_target": float(tgt[rows_mask].any(-1).float().mean())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-410m")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tasks", required=True, help="comma-separated related items, e.g. sva_simple,sva_rc")
    ap.add_argument("--concepts", required=True,
                    help="comma-separated selector concepts from concepts.py, optionally name:param=value;param=value")
    ap.add_argument("--n_context", default="0,3")
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--min_rows", type=int, default=24, help="skip condition subsets with fewer scored rows")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bos", type=int, default=1, help="0 for models trained without <bos> (pdec.ppt runs/paper)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    model, tok = load_model(a.model, a.revision, a.device)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    lt = layer_types(model)
    hybrid = any(t != "full_attention" for t in lt)
    concepts = {c: concept_fn(c) for c in a.concepts.split(",")}
    nc = [int(x) for x in a.n_context.split(",")]
    default_rev = "main" if model.config.model_type == "olmicro" else "step143000"

    res = {"model": a.model, "revision": a.revision or default_rev, "n_layers": L, "n_heads": H,
           "layer_types": lt, "weights_grid": WEIGHTS, "roles": ROLES, "subsets": {}}
    for t in a.tasks.split(","):
        task = make_task(t, tok, seed=99, heldout=True, n_context=nc, bos=bool(a.bos))
        P, S, M, conds, rows, R = collect(model, tok, task, a.n_batches, a.batch_size, concepts)
        N = P.size(2)
        subsets = {f"{t}": torch.ones(N, dtype=torch.bool)}
        for key in ("number", "attractor"):
            for v in sorted({c[key] for c in conds} - {"none", "?"}):
                subsets[f"{t}|{key}={v}"] = torch.tensor([c[key] == v for c in conds])
        for name, rm in subsets.items():
            if int(rm.sum()) < a.min_rows:
                continue
            r = scan(P, S, M, rm.to(P.device))
            res["subsets"][name] = {"n_rows": int(rm.sum()), "examples": rows if name == t else [],
                                    "role_mass": R[:, :, rm].mean(2).tolist(),
                                    "concepts": {c: {k: (v.cpu().tolist() if torch.is_tensor(v) else v)
                                                     for k, v in d.items()} for c, d in r.items()}}
        print(f"{t}: {N} scored rows; subsets "
              f"{[(k, int(v.sum())) for k, v in subsets.items()]}", flush=True)

    summary = {}
    names = list(res["subsets"])
    for c in concepts:
        get = lambda k: np.array([res["subsets"][s]["concepts"][c][k] for s in names])
        mass, w, iou = get("mass"), get("w"), get("iou")
        consistent = (w > 0).all(0)
        worst = mass.min(0)
        order = np.argsort(-worst, axis=None)
        top = []
        for flat in order[:a.top * 4]:
            l, h = divmod(int(flat), H)
            top.append({"head": f"L{l}H{h}", "layer_type": lt[l], "depth": round(l / max(L - 1, 1), 2),
                        "consistent": bool(consistent[l, h]),
                        "worst_mass": float(worst[l, h]), "mean_mass": float(mass[:, l, h].mean()),
                        "mean_iou": float(iou[:, l, h].mean()),
                        "per_subset": {s: {"mass": round(float(mass[k, l, h]), 3), "w": float(w[k, l, h]),
                                           "iou": round(float(iou[k, l, h]), 3)} for k, s in enumerate(names)}})
        full_mask = np.array([t == "full_attention" for t in lt])[:, None]
        summary[c] = {
            "n_consistent": int(consistent.sum()),
            "n_consistent_full_attn": int((consistent & full_mask).sum()),
            "n_consistent_linear_attn": int((consistent & ~full_mask).sum()),
            "top": top,
        }
    res["summary"] = summary
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))

    items = [s for s in names if "|" not in s]
    for c, sm in summary.items():
        print(f"\n== {c}: {sm['n_consistent']} of {L * H} heads have w > 0 on all {len(names)} subsets; "
              f"top by worst-subset mass (mass / w per item)")
        print(f"{'head':10s} {'depth':>5s} {'cons':>4s} {'worst':>6s} {'iou':>5s}  " +
              "  ".join(f"{s.split('_', 1)[-1][:14]:>14s}" for s in items))
        for r in sm["top"][:a.top]:
            tag = (" [A]" if r["layer_type"] == "full_attention" else " [G]") if hybrid else ""
            print(f"{r['head'] + tag:10s} {r['depth']:5.2f} {'y' if r['consistent'] else '-':>4s} {r['worst_mass']:6.2f} "
                  f"{r['mean_iou']:5.2f}  " + "  ".join(
                      f"{r['per_subset'][s]['mass']:8.2f} /{r['per_subset'][s]['w']:4g}" for s in items))


if __name__ == "__main__":
    main()
