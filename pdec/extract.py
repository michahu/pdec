from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from .forward import GraphModel, GraphParams
from .graph import config_from_json, head_node, is_linear_layer, layer_keys, mlp_node, parse_path, path_node
from .model_utils import embed_table, final_norm, frozen_norm, head_norm_scale, load_model, position_groups
from .model_utils import unembed as unembed_module
from .prune import evaluate, task_loss
from .tasks import make_task

DESCRIPTORS = ["self", "prev", "prev2", "bos", "same_tok", "after_same_tok", "before_same_tok"]
DESCRIPTOR_DOC = {
    "self": "key is the query position (j == i)",
    "prev": "key is the previous position (j == i-1)",
    "prev2": "key is two back (j == i-2)",
    "bos": "key is position 0 (<bos>)",
    "same_tok": "key token == query token (earlier occurrence)",
    "after_same_tok": "token before the key == query token (induction target)",
    "before_same_tok": "token after the key == query token",
}


class Program:

    def __init__(self, config, num_heads):
        self.var = {"wte": "token", "bias": "bias"}
        self.stmts = []
        counters = defaultdict(int)

        def new(prefix):
            counters[prefix] += 1
            return f"{prefix}{counters[prefix]}"

        for l in layer_keys(config):
            c = config[l]
            lin = is_linear_layer(c)
            for h in range(num_heads):
                if not c["v"][h]:
                    continue
                if lin:
                    gid = new("d")
                    name = head_node(l, h)
                    g_srcs = c["g"][h] if "g" in c else []
                    self.stmts.append(dict(
                        op="gdn", id=gid, layer=l, head=h,
                        q=c["q"][h], k=c["k"][h], v=c["v"][h], g=g_srcs,
                        q_vars=[self.var[s] for s in c["q"][h]],
                        k_vars=[self.var[s] for s in c["k"][h]],
                        v_vars=[self.var[s] for s in c["v"][h]],
                        g_vars=[self.var[s] for s in g_srcs],
                        path=name,
                    ))
                    self.var[name] = gid
                    continue
                sels = []
                for q, k, part in c["qk"][h]:
                    sid = new("s")
                    self.stmts.append(dict(op="select", id=sid, layer=l, head=h, q=q, k=k, part=part,
                                           q_var=self.var[q], k_var=self.var[k]))
                    sels.append(sid)
                g_srcs = c["g"][h] if "g" in c else []
                for p in c["v"][h]:
                    aid = new("a")
                    name = path_node(l, h, p)
                    stmt = dict(op="aggregate", id=aid, layer=l, head=h, selectors=sels, value=p,
                                value_var=self.var[p], path=name)
                    if g_srcs:
                        stmt["gate"] = g_srcs
                        stmt["gate_vars"] = [self.var[s] for s in g_srcs]
                    self.stmts.append(stmt)
                    self.var[name] = aid
            if c["mlp"]:
                mid = new("m")
                self.stmts.append(dict(op="mlp", id=mid, layer=l, inputs=c["mlp"], input_vars=[self.var[s] for s in c["mlp"]]))
                self.var[mlp_node(l)] = mid
        for p in config["lm_head"]:
            self.stmts.append(dict(op="proj_to_vocab", id=new("logits"), input=p, input_var=self.var[p]))
        self.stmts.append(dict(op="proj_to_vocab", id=new("logits"), input="bias", input_var="bias"))

    def render(self):
        lines = []
        logits = []
        for s in self.stmts:
            head = f"L{s['layer']}H{s['head']}" if "head" in s else None
            if s["op"] == "select":
                rhs = f"select(q={s['q_var']}, k={s['k_var']}, part='{s['part']}', head='{head}')"
            elif s["op"] == "aggregate":
                gate = f", g=[{', '.join(s['gate_vars'])}]" if s.get("gate_vars") else ""
                selectors = "+".join(s["selectors"]) or "[]"
                rhs = f"aggregate(s={selectors}, v={s['value_var']}{gate}, head='{head}')"
            elif s["op"] == "gdn":
                rhs = (f"gdn(q=[{', '.join(s['q_vars'])}], k=[{', '.join(s['k_vars'])}], "
                       f"v=[{', '.join(s['v_vars'])}], g=[{', '.join(s['g_vars'])}], head='{head}')")
            elif s["op"] == "mlp":
                inputs = [*s["input_vars"], f"layer={s['layer']}"]
                rhs = f"mlp({', '.join(inputs)})"
            else:
                rhs = f"proj_to_vocab({s['input_var']})"
                logits.append(s["id"])
            lines.append(f"{s['id']} = {rhs}")
        lines.append(f"prediction = softmax({' + '.join(logits)})")
        return "\n".join(lines)


def descriptor_masks(input_ids, valid):
    B, T = input_ids.shape
    dev = input_ids.device
    i = torch.arange(T, device=dev)[:, None]
    j = torch.arange(T, device=dev)[None, :]
    causal = (j <= i)[None] & valid[:, :, None] & valid[:, None, :]
    tq = input_ids[:, :, None]
    tk = input_ids[:, None, :]
    prev_k = torch.cat([input_ids.new_full((B, 1), -1), input_ids[:, :-1]], 1)[:, None, :]
    next_k = torch.cat([input_ids[:, 1:], input_ids.new_full((B, 1), -1)], 1)[:, None, :]
    m = {
        "self": (j == i)[None].expand(B, T, T),
        "prev": (j == i - 1)[None].expand(B, T, T),
        "prev2": (j == i - 2)[None].expand(B, T, T),
        "bos": (j == 0)[None].expand(B, T, T),
        "same_tok": (tk == tq) & (j < i)[None],
        "after_same_tok": (prev_k == tq) & (j < i)[None] & (j >= 1)[None],
        "before_same_tok": (next_k == tq) & (j + 1 < i)[None],
    }
    return {k: v & causal for k, v in m.items()}, causal


def tok_str(tok, i):
    return tok.convert_ids_to_tokens(int(i)).replace("Ġ", "␣").replace("Ċ", "\\n")


def chain_vector(gm, gp, path, token_ids, group=None):
    hops, origin = parse_path(path)
    if origin != "wte":
        return None
    group = gp.G - 1 if group is None else group
    x = embed_table(gm.model)[token_ids]
    src = "wte"
    for l, h in reversed(hops):
        lw = gm.lw[l]
        if is_linear_layer(gm.config[l]) or lw.W_gate is not None:
            return None
        lv = gp.get("log_var", (l, "v", h, src))[group]
        x = frozen_norm(x, lw.ln1, lv.exp())
        x = x @ lw.Wv[h].T @ lw.Wo[h].T
        if lw.attn_post is not None:
            x = frozen_norm(x, lw.attn_post, gp.get("log_var", (l, "attn_out"))[group].exp())
        src = path_node(l, h, src)
    return x


def chain_query_key(gm, gp, item, token_ids, l, h, act, group=None):
    group = gp.G - 1 if group is None else group
    lw = gm.lw[l]
    if is_linear_layer(gm.config[l]):
        return None
    x = embed_table(gm.model)[token_ids] if item == "wte" else chain_vector(gm, gp, item, token_ids, group)
    if x is None:
        return None
    lv = gp.get("log_var", (l, act, h))[group]
    x = frozen_norm(x, lw.ln1, lv.exp())
    x = x @ (lw.Wq if act == "q" else lw.Wk)[h].T
    norm = lw.q_norm if act == "q" else lw.k_norm
    if norm is None:
        return x
    lv_qk = gp.get("log_var", (l, f"{act}n", h))[group] if lw.ln1 is not None else lv
    return x * head_norm_scale(norm, h, gm.dims.hd, lv_qk.exp())


def unembed(gm, gp, x, group=None):
    group = gp.G - 1 if group is None else group
    lv = gp.get("log_var", ("lm_head",))[group]
    y = frozen_norm(x, final_norm(gm.model), lv.exp())
    return y @ unembed_module(gm.model).weight.T


@torch.no_grad()
def collect(gm: GraphModel, gp: GraphParams, task, tok, n_batches, bz, cand_tokens):
    dev = gm.model.device
    L, H, rot = gm.dims.L, gm.dims.H, gm.dims.rot
    c = gm.config
    ev = {"heads": {}, "terms": {}, "logits_paths": {}}
    acc_head = defaultdict(lambda: defaultdict(float))
    acc_term = defaultdict(lambda: defaultdict(float))
    examples = defaultdict(list)
    n_q = defaultdict(float)
    term_kl = defaultdict(float)
    path_share = defaultdict(float)
    n_scored = 0
    max_off = 16
    use_pair = task.objective == "pair_kl"

    for b in range(n_batches):
        input_ids, labels, valid, alts = task.batch(bz, dev)
        use_pair = alts is not None
        rec = {"_want": {"probs", "terms", "acts"}}
        ones = gm.all_on(input_ids.size(0), dev)
        logits = gm(input_ids, ones, gp, record=rec)
        desc, causal = descriptor_masks(input_ids, valid)
        qmask = valid.clone()
        qmask[:, 0] = False
        T = input_ids.size(1)
        offs = (torch.arange(T, device=dev)[:, None] - torch.arange(T, device=dev)[None, :])[None].expand_as(causal)

        for l in range(L):
            probs = rec[("probs", l)]
            for h in range(H):
                if not c[l]["v"][h]:
                    continue
                key = f"L{l}H{h}"
                p = probs[:, h]
                nq = qmask.sum().item()
                n_q[key] += nq
                for d, m in desc.items():
                    acc_head[key][d] += (p * m).sum(-1)[qmask].sum().item()
                if b == 0:
                    for bi in range(min(3, input_ids.size(0))):
                        for i in range(1, int(valid[bi].sum())):
                            top = p[bi, i].topk(min(3, i + 1))
                            row = ", ".join(f"{tok_str(tok, input_ids[bi, j])}[{int(j)}]:{w:.2f}" for w, j in zip(top.values.tolist(), top.indices.tolist()))
                            examples[key].append(f"{tok_str(tok, input_ids[bi, i])}[{i}] -> {row}")
                if ("terms", l, h) not in rec:
                    continue
                terms, C = rec[("terms", l, h)]
                for ti, t in enumerate(terms):
                    tkey = f"L{l}H{h}|{t[0]}|{t[1]}|{t[2]}"
                    Ct = C[ti]
                    a = acc_term[tkey]
                    sel = causal & qmask[:, :, None]
                    vals = Ct[sel]
                    a["n"] += vals.numel()
                    a["sum"] += vals.sum().item()
                    a["sumsq"] += (vals ** 2).sum().item()
                    for d, m in desc.items():
                        on = m & sel
                        a[f"on_{d}"] += Ct[on].sum().item()
                        a[f"non_{d}"] += on.sum().item()
                    for o in range(max_off):
                        mo = sel & (offs == o)
                        a[f"off_sum_{o}"] += Ct[mo].sum().item()
                        a[f"off_n_{o}"] += mo.sum().item()
                        a[f"off_sumsq_{o}"] += (Ct[mo] ** 2).sum().item()

        n_imp = min(2, n_batches)
        if b < n_imp:
            for pi, k in enumerate(gm.param_keys):
                m = ones.clone()
                m[:, pi] = 0
                term_kl[f"L{k[0]}H{k[1]}|{k[2]}|{k[3]}|{k[4]}"] += task_loss(task.objective, gm(input_ids, m, gp), logits, labels, alts).item() / n_imp

        sel = labels[:, 1:] != -100
        pred = logits[:, :-1].argmax(-1)
        lnf = final_norm(gm.model)
        W_U = unembed_module(gm.model).weight
        lv = gp.get("log_var", ("lm_head",))
        g = position_groups(T, gp.G, dev)
        for p in c["lm_head"]:
            x = rec["acts"][p][:, :-1]
            y = frozen_norm(x, lnf, lv[g[:-1]].exp()[None, :, None])
            w = W_U[pred]
            if alts is not None:
                w = W_U[labels[:, 1:].clamp(min=0)] - W_U[alts[:, 1:].clamp(min=0)]
            path_share[p] += (y * w).sum(-1)[sel].sum().item()
        n_scored += sel.sum().item()

    for key, a in acc_head.items():
        l_idx = int(key[1:].split("H")[0])
        ev["heads"][key] = {"layer_type": gm.lw[l_idx].layer_type,
                            "attention_mass": {d: a[d] / max(n_q[key], 1) for d in DESCRIPTORS},
                            "examples": examples[key][:12]}
    for tkey, a in acc_term.items():
        n = max(a["n"], 1)
        mean = a["sum"] / n
        var = max(a["sumsq"] / n - mean ** 2, 1e-12)
        prof = {o: a[f"off_sum_{o}"] / a[f"off_n_{o}"] for o in range(max_off) if a[f"off_n_{o}"] > 0}
        within = sum(a[f"off_sumsq_{o}"] - a[f"off_sum_{o}"] ** 2 / a[f"off_n_{o}"] for o in prof)
        n_prof = sum(a[f"off_n_{o}"] for o in prof)
        if n_prof:
            prof_mean = sum(a[f"off_sum_{o}"] for o in prof) / n_prof
            prof_var = max(sum(a[f"off_sumsq_{o}"] for o in prof) / n_prof - prof_mean ** 2, 1e-12)
            offset_r2 = max(0.0, min(1.0, 1.0 - (within / n_prof) / prof_var))
        else:
            offset_r2 = None
        contrast = {}
        for d in DESCRIPTORS:
            non = a[f"non_{d}"]
            if non > 0 and non < n:
                on_mean = a[f"on_{d}"] / non
                off_mean = (a["sum"] - a[f"on_{d}"]) / (n - non)
                contrast[d] = (on_mean - off_mean) / var ** 0.5
        ev["terms"][tkey] = {
            "importance_kl": term_kl.get(tkey, 0.0), "mean": mean, "std": var ** 0.5,
            "offset_profile": prof,
            "offset_r2": offset_r2,
            "descriptor_contrast_in_std": contrast,
        }
    ev["logit_measure"] = ("logit difference good - bad" if use_pair
                           else "logit on predicted token")
    for p, v in path_share.items():
        ev["logits_paths"][p] = {"mean_logit_on_predicted_token": v / max(n_scored, 1)}

    cand = torch.tensor(cand_tokens, device=dev)
    for p in c["lm_head"]:
        x = chain_vector(gm, gp, p, cand)
        if x is None:
            continue
        lg = unembed(gm, gp, x)
        top = lg.topk(5, -1).indices
        rank = (lg > lg.gather(1, cand[:, None])).sum(-1)
        ev["logits_paths"][p].update({
            "ov_copy_rate_top1": (top[:, 0] == cand).float().mean().item(),
            "ov_median_rank_of_input_token": rank.float().median().item(),
            "ov_examples": [f"{tok_str(tok, t)} -> " + " ".join(tok_str(tok, u) for u in top[i].tolist())
                            for i, t in enumerate(cand[:8].tolist())],
        })
    for l in range(L):
        for h in range(H):
            for q, k, part in c[l]["qk"][h]:
                if part != "pass" or q == "bias" or k == "bias":
                    continue
                Q = chain_query_key(gm, gp, q, cand, l, h, "q")
                K = chain_query_key(gm, gp, k, cand, l, h, "k")
                if Q is None or K is None:
                    continue
                S = (Q[:, rot:] @ K[:, rot:].T) * gm.lw[l].scaling
                eye = torch.eye(len(cand), device=dev, dtype=torch.bool)
                tkey = f"L{l}H{h}|{q}|{k}|{part}"
                ev["terms"].setdefault(tkey, {})["token_bilinear"] = {
                    "diag_mean": S[eye].mean().item(), "offdiag_mean": S[~eye].mean().item(),
                    "offdiag_std": S[~eye].std().item(),
                    "diag_is_row_max_rate": (S.argmax(1) == torch.arange(len(cand), device=dev)).float().mean().item(),
                }
    return ev


@torch.no_grad()
def corpus_profiles(model, tok, heads, n_batches=4, bz=16, seq_len=64, bos=True):
    task = make_task("corpus", tok, seq_len=seq_len, heldout=True, bos=bos)
    acc = defaultdict(lambda: defaultdict(float))
    n_q = 0
    examples = defaultdict(list)
    for b in range(n_batches):
        input_ids, _, valid, _ = task.batch(bz, model.device)
        att = model(input_ids, output_attentions=True).attentions
        desc, _ = descriptor_masks(input_ids, valid)
        qmask = valid.clone()
        qmask[:, 0] = False
        n_q += qmask.sum().item()
        for (l, h) in heads:
            p = att[l][:, h]
            for d, m in desc.items():
                acc[f"L{l}H{h}"][d] += (p * m).sum(-1)[qmask].sum().item()
            if b == 0:
                flat = p[0].clone()
                flat[:, 0] = 0
                vals, idx = flat.flatten().topk(10)
                T = p.size(-1)
                for w, k in zip(vals.tolist(), idx.tolist()):
                    i, j = divmod(k, T)
                    examples[f"L{l}H{h}"].append(f"{tok_str(tok, input_ids[0, i])}[{i}] -> {tok_str(tok, input_ids[0, j])}[{j}] ({w:.2f})")
    return {k: {"attention_mass": {d: v[d] / n_q for d in DESCRIPTORS}, "top_edges_first_window": examples[k]}
            for k, v in acc.items()}


def _head_sort_key(name):
    l, h = name[1:].split("H")
    return (int(l), int(h))


def render_md(prog_text, ev, metrics, task_desc):
    out = ["# Evidence digest", "", f"Task: {task_desc}", "",
           "Fidelity of the decompiled (stage-3) graph vs the original model on held-out task data:",
           "```", json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=1), "```", "",
           "## Program skeleton", "```python", prog_text, "```", "",
           "## Descriptors", *[f"- `{k}`: {v}" for k, v in DESCRIPTOR_DOC.items()], "",
           "## Heads (attention mass per descriptor, decompiled graph on task data)"]
    for key, hv in sorted(ev["heads"].items(), key=lambda kv: _head_sort_key(kv[0])):
        mass = ", ".join(f"{d}={m:.2f}" for d, m in hv["attention_mass"].items())
        out += [f"### {key}", f"mass: {mass}"]
        if "corpus" in hv:
            cm = ", ".join(f"{d}={m:.2f}" for d, m in hv["corpus"]["attention_mass"].items())
            out += [f"corpus (original model): {cm}", "corpus top edges: " + "; ".join(hv["corpus"]["top_edges_first_window"][:6])]
        out += ["example rows (query -> top keys):", "```", *hv["examples"][:8], "```"]
    out += ["", "## Selector terms (sorted by importance)",
            "| term | importance KL | std | offset R² | strongest descriptor contrasts (in std) | offset profile 0..5 | token bilinear |",
            "|---|---|---|---|---|---|---|"]
    for tkey, tv in sorted(ev["terms"].items(), key=lambda kv: -kv[1].get("importance_kl", 0)):
        con = tv.get("descriptor_contrast_in_std", {})
        top = ", ".join(f"{d}:{v:+.2f}" for d, v in sorted(con.items(), key=lambda kv: -abs(kv[1]))[:3])
        prof = " ".join(f"{tv['offset_profile'].get(o, float('nan')):.2f}" for o in range(6)) if "offset_profile" in tv else ""
        tb = tv.get("token_bilinear")
        tbs = f"diag {tb['diag_mean']:.2f} vs off {tb['offdiag_mean']:.2f}±{tb['offdiag_std']:.2f}, diag=argmax {tb['diag_is_row_max_rate']:.2f}" if tb else ""
        r2 = tv.get("offset_r2")
        out.append(f"| `{tkey}` | {tv.get('importance_kl', 0):.4f} | {tv.get('std', 0):.2f} | "
                   f"{'' if r2 is None else f'{r2:.2f}'} | {top} | {prof} | {tbs} |")
    out += ["", "## Unembedding paths"]
    for p, pv in ev["logits_paths"].items():
        out.append(f"- `{p}`: mean {ev.get('logit_measure', 'logit on predicted token')} "
                   f"{pv['mean_logit_on_predicted_token']:.2f}"
                   + (f"; OV copy rate {pv['ov_copy_rate_top1']:.2f}, median rank of input token {pv['ov_median_rank_of_input_token']:.0f}; "
                      + "; ".join(pv["ov_examples"][:4]) if "ov_copy_rate_top1" in pv else ""))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--task", default=None, help="defaults to the task the run was pruned on")
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--corpus", action="store_true", help="also profile circuit heads on natural text")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    meta = json.loads((run / "stage3.json").read_text())
    model, tok = load_model(cfg["model"], cfg["revision"], args.device, getattr(torch, cfg.get("dtype", "float32")))
    config = config_from_json(meta["config_pruned"])
    gp, _ = GraphParams.load(run / "stage3.pt", device=model.device)
    gm = GraphModel(model, config, 3, "linear", gp.G)
    task_name = args.task or cfg["task"]
    same = task_name == cfg["task"]
    task = make_task(task_name, tok, seed=777, heldout=True, objective=cfg.get("objective") if same else None,
                     **(cfg["task_kwargs"] if same else {}))

    metrics = evaluate(gm, gp, lambda b: gm.all_on(b, model.device), task, 20, 32)
    prog = Program(config, gm.dims.H)
    cand = getattr(task, "cands", None) or list(range(1000, 1200))
    ev = collect(gm, gp, task, tok, args.n_batches, args.batch_size, cand[:200])
    if args.corpus:
        heads = [(int(k[1:].split("H")[0]), int(k.split("H")[1])) for k in ev["heads"]]
        for k, v in corpus_profiles(model, tok, heads, bos=cfg["task_kwargs"].get("bos", True)).items():
            ev["heads"][k]["corpus"] = v

    out = run / "extract"
    out.mkdir(exist_ok=True)
    text = prog.render()
    (out / "program_drasp.py").write_text(text + "\n")
    (out / "ir.json").write_text(json.dumps({"statements": prog.stmts, "var_of_source": prog.var,
                                             "revision": cfg["revision"], "task": task_name}, indent=1))
    (out / "evidence.json").write_text(json.dumps({"metrics": metrics, **ev}, indent=1))
    (out / "EVIDENCE.md").write_text(render_md(text, ev, metrics, task.describe()))
    print(text)
    print("decompiled-graph fidelity:", metrics)


if __name__ == "__main__":
    main()
