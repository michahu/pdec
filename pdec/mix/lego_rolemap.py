from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ..harness import Context, load_graph
from ..model_utils import load_model
from ..tasks import make_task
from . import lego_concepts as LC

CLAUSE = ["lhs", "eq", "mod", "arg", "sep"]
QUERY = ["qvar", "qeq", "qval"]


def key_labels(P, i):
    lab = {0: "bos", i: "self"}
    s = P["slot"][i]
    if s >= 0:
        rel = {"own": s, "parent": P["parent"][s], "child": P["child"][s]}
    else:
        d = len(P["hops"]) - 1
        rel = {("root" if h == d and h > 0 else f"hop{h}"): x for h, x in enumerate(P["hops"])}
        x, h = (P["hops"][0] if P["hops"] else None), 0
        while x is not None and P["child"][x] is not None:
            x, h = P["child"][x], h + 1
            rel[f"down{h}"] = x
    for name, x in rel.items():
        if x is None:
            continue
        for k, kr in enumerate(CLAUSE):
            p = 2 + 5 * x + k
            if p <= i:
                lab.setdefault(p, f"{name}.{kr}")
    if s < 0:
        for p, nm in [(2 + 5 * P["m"], "q.Output"), (3 + 5 * P["m"], "q.qvar")]:
            if p <= i:
                lab.setdefault(p, nm)
    return lab


def graph_heads(run):
    statements = json.loads((Path(run) / "extract" / "ir.json").read_text())["statements"]
    return list(dict.fromkeys(f"L{s['layer']}H{s['head']}" for s in statements
                              if s["op"] in ("aggregate", "gdn")))


@torch.no_grad()
def rolemap(run, source="graph", n_batches=4, batch_size=128, device="cpu", heads=None):
    args = json.loads((Path(run) / "args.json").read_text())
    model, tok = load_model(args["model"], revision=args.get("revision"), device=device,
                            dtype=getattr(torch, args.get("dtype", "float32")))
    task = make_task(args["task"], tok, seed=4242, heldout=True, objective=args.get("objective"),
                     **args.get("task_kwargs", {}))
    gm, gp, masks_fn, _ = load_graph(run, model, task) if source == "graph" else (None, None, None, None)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    heads = heads or [(l, h) for l in range(L) for h in range(H)]
    acc = defaultdict(lambda: defaultdict(float))
    cnt = defaultdict(int)
    lex = defaultdict(list)
    for _ in range(n_batches):
        ids = task.batch(batch_size, model.device)[0]
        if source == "graph":
            rec = {"_want": {"probs"}}
            gm(ids, masks_fn(ids.size(0)), gp, record=rec)
            probs = {l: rec[("probs", l)] for l in range(L) if ("probs", l) in rec}
        else:
            probs = dict(enumerate(model(ids, output_attentions=True).attentions))
        for b in range(ids.size(0)):
            row_ids = ids[b].tolist()
            ctx = Context(row_ids, tok)
            P = LC.parse(ctx)
            for i in range(ctx.T):
                r = P["role"][i]
                if r not in CLAUSE + QUERY:
                    continue
                lab = key_labels(P, i)
                keys = [r] + ([f"{r}@d{len(P['hops']) - 1}"] if r in QUERY else [])
                for key in keys:
                    cnt[key] += 1
                for l, h in heads:
                    if l not in probs:
                        continue
                    row = probs[l][b, h, i, : i + 1].float().cpu().numpy()
                    for p, w in enumerate(row):
                        for key in keys:
                            acc[(f"L{l}H{h}", key)][lab.get(p, "other")] += float(w)
                    if l == 0 and r in QUERY:
                        lex[(f"L{l}H{h}", r)].append((row, row_ids[: i + 1]))
    out = {}
    for (hd, r), d in acc.items():
        out.setdefault(hd, {})[r] = {k: v / cnt[r] for k, v in sorted(d.items(), key=lambda x: -x[1])}
    for (hd, r), rows in lex.items():
        out[hd][f"lex:{r}"] = fit_token_logits(rows, tok)
    return out


def fit_token_logits(rows, tok, steps=400, lr=0.1):
    with torch.enable_grad():
        V = len(tok)
        n, T = len(rows), max(len(x) for _, x in rows)
        A = torch.zeros(n, T)
        ids = torch.zeros(n, T, dtype=torch.long)
        mask = torch.zeros(n, T, dtype=torch.bool)
        for k, (row, x) in enumerate(rows):
            A[k, : len(x)], ids[k, : len(x)], mask[k, : len(x)] = torch.as_tensor(row), torch.as_tensor(x), True
        w = torch.zeros(V, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        for _ in range(steps):
            logq = w[ids].masked_fill(~mask, float("-inf")).log_softmax(-1)
            loss = -(A * logq.masked_fill(~mask, 0)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            q = w[ids].masked_fill(~mask, float("-inf")).softmax(-1)
            iou = (torch.minimum(A, q).sum(-1) / torch.maximum(A, q).sum(-1)).mean().item()
            seen = sorted(set(ids[mask].tolist()))
            ws = {tok.decode([t]).strip(): float(w[t]) for t in seen}
    lo = min(ws.values())
    res = {t: round(v - lo, 1) for t, v in sorted(ws.items(), key=lambda x: -x[1]) if v - lo >= 1.0}
    res["_iou"] = round(iou, 3)
    return res


CONCEPT_OF = {"bos": "LC.bos", "self": "LC.self_pos", "q.qvar": "LC.own_lhs_or_query", "q.Output": "LC.out_token"}


def concept_src(label):
    if label in CONCEPT_OF:
        return CONCEPT_OF[label]
    rel, _, role = label.partition(".")
    if rel in ("own", "parent", "child"):
        return f'LC.{rel}("{role}")'
    if rel.startswith("hop"):
        return f'LC.hop({int(rel[3:])}, "{role}")'
    if rel == "root":
        return f'LC.root("{role}")'
    if rel.startswith("down"):
        return f'LC.down({int(rel[4:])}, "{role}")'
    return None


def write_semantics(table, path, heads, min_role=0.25, min_label=0.12, n_keys=16):
    lines = ["from pdec.mix import lego_concepts as LC", "", "SELECTORS = {"]
    def mix(row):
        labs = [(k, v) for k, v in row.items() if k != "other" and v >= min_label and concept_src(k)]
        if not labs or sum(v for _, v in labs) < min_role:
            return None
        rest = max(1 - sum(v for _, v in labs), 0.02) / max(n_keys - len(labs), 1)
        body = ", ".join(f"({concept_src(k)}, {round(float(np.log(v / rest)), 1)})" for k, v in labs)
        return f"LC.weighted([{body}])"

    for hd in heads:
        tab, entries = table.get(hd, {}), []
        for r in CLAUSE + QUERY:
            if f"lex:{r}" in tab:
                lx = {t: w for t, w in tab[f"lex:{r}"].items() if t != "_iou"}
                entries.append(f'        "{r}": LC.token_logits({lx!r}),')
                continue
            per_d = {int(k.split("@d")[1]): mix(v) for k, v in tab.items() if k.startswith(f"{r}@d")}
            if r in QUERY and per_d and len(set(per_d.values())) > 1:
                body = ", ".join(f"{d}: {m}" for d, m in sorted(per_d.items()) if m)
                if body:
                    entries.append(f'        "{r}": LC.by_depth({{{body}}}),')
            elif tab.get(r) and (entry := mix(tab[r])):
                entries.append(f'        "{r}": {entry},')
        if not entries:
            continue
        lines += [f'    "{hd}": LC.by_role({{'] + entries + ["    }),"]
    lines.append("}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--source", choices=["graph", "model"], default="graph")
    ap.add_argument("--heads", default=None, help="comma-separated, e.g. L3H1,L4H2 (default: all)")
    ap.add_argument("--n_batches", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--show", type=float, default=0.25)
    ap.add_argument("--write_semantics", default=None, help="also write a semantics.py here (heads: --heads, or all "
                    "heads of the decompiled graph's ir.json)")
    a = ap.parse_args()
    heads = [(int(x[1:].split("H")[0]), int(x.split("H")[1])) for x in a.heads.split(",")] if a.heads else None
    out = rolemap(a.run, a.source, a.n_batches, a.batch_size, a.device, heads)
    (Path(a.run) / f"rolemap_{a.source}.json").write_text(json.dumps(out, indent=1))
    if a.write_semantics:
        hs = a.heads.split(",") if a.heads else graph_heads(a.run)
        write_semantics(out, a.write_semantics, hs)
    for hd in sorted(out, key=lambda x: (int(x[1:].split("H")[0]), int(x.split("H")[1]))):
        cells = [f"{r} {k}:{v:.2f}" for r in CLAUSE + QUERY if r in out[hd]
                 for k, v in list(out[hd][r].items())[:3] if k != "other" and v >= a.show]
        if cells:
            print(f"{hd}: " + " | ".join(cells))


if __name__ == "__main__":
    main()
