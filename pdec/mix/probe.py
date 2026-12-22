from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPTNeoXForCausalLM

from .skills import make_family


def positions(fam):
    m = fam.k * fam.chains
    return dict(m=m, out=2 + 5 * m, qvar=3 + 5 * m, qeq=4 + 5 * m, qval=5 + 5 * m, ans=6 + 5 * m)


def structure(fam, d, meta):
    k = fam.k
    slot_of = np.argsort(meta["slot_clause"], 1)
    q = meta["q_chain"]
    hop_slot = np.stack([slot_of[np.arange(len(q)), q * k + (d - h)] for h in range(d + 1)], 1)
    return slot_of, hop_slot


def key_masks(fam, d, meta, T):
    P = positions(fam)
    n = len(meta["q_chain"])
    slot_of, hop_slot = structure(fam, d, meta)
    clause_pos = lambda slot: 2 + 5 * slot[:, None] + np.arange(5)[None]
    masks = {}
    for h in range(fam.k):
        m = np.zeros((n, T), bool)
        if h <= d:
            np.put_along_axis(m, clause_pos(hop_slot[:, h]), True, 1)
        masks[f"hop{h}"] = m
    other = np.zeros((n, T), bool)
    chain_of_slot = meta["slot_clause"] // fam.k
    for s in range(P["m"]):
        sel = chain_of_slot[:, s] != meta["q_chain"]
        other[sel, 2 + 5 * s: 7 + 5 * s] = True
    masks["other"] = other
    masks["bos"] = np.zeros((n, T), bool)
    masks["bos"][:, 0] = True
    masks["qvar"] = np.zeros((n, T), bool)
    masks["qvar"][:, P["qvar"]] = True
    ids = meta["ids"]
    body = np.zeros((n, T), bool)
    body[:, 2:2 + 5 * P["m"]] = True
    role = (np.arange(T) - 2) % 5
    masks["const"] = body & ((ids == fam.id["0"]) | (ids == fam.id["1"]))
    masks["mods"] = body & (role == 2)[None]
    masks["nots"] = body & (ids == fam.id["not"])
    return masks


def clause_concepts(fam, meta, attn):
    k, m = fam.k, fam.k * fam.chains
    n = attn.size(0)
    sc = meta["slot_clause"]
    slot_of = np.argsort(sc, 1)
    out = {}
    for r, role in enumerate(["lhs", "eq", "mod", "arg", "sep"]):
        acc = {}
        cnt = {}
        for s in range(m):
            qp = 2 + 5 * s + r
            row = attn[:, :, qp, :]
            ch, dep = sc[:, s] // k, sc[:, s] % k
            for r2, role2 in enumerate(["lhs", "mod", "arg"]):
                kp = 2 + 5 * s + [0, 2, 3][r2]
                if kp <= qp:
                    acc.setdefault(f"own_{role2}", 0)
                    acc[f"own_{role2}"] = acc[f"own_{role2}"] + row[:, :, kp].sum(0)
                    cnt[f"own_{role2}"] = cnt.get(f"own_{role2}", 0) + n
            for name, rel_dep in (("parent", dep - 1), ("child", dep + 1)):
                ok = (rel_dep >= 0) & (rel_dep < k)
                ps = slot_of[np.arange(n), np.clip(ch * k + rel_dep, 0, m - 1)]
                ok &= (2 + 5 * ps + 4) <= qp
                if ok.any():
                    idx = torch.as_tensor(np.flatnonzero(ok), device=attn.device)
                    kp = torch.as_tensor(2 + 5 * ps[ok][:, None] + np.arange(5)[None], device=attn.device)
                    mass = row[idx].gather(-1, kp[:, None, :].expand(-1, row.size(1), -1)).sum(-1)
                    acc[name] = acc.get(name, 0) + mass.sum(0)
                    cnt[name] = cnt.get(name, 0) + int(ok.sum())
        out[role] = {c: (acc[c] / cnt[c]).tolist() for c in acc}
    return out


def fit_probe(X, y, n_cls, lam=1e-2):
    n = X.size(0)
    g = torch.Generator(device="cpu").manual_seed(0)
    perm = torch.randperm(n, generator=g).to(X.device)
    tr, te = perm[: int(0.7 * n)], perm[int(0.7 * n):]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-5
    Xn = torch.cat([(X - mu) / sd, torch.ones(n, 1, device=X.device)], 1).double()
    Y = F.one_hot(y, n_cls).double()
    A = Xn[tr].T @ Xn[tr] + lam * len(tr) * torch.eye(Xn.size(1), device=X.device, dtype=torch.float64)
    W = torch.linalg.solve(A, Xn[tr].T @ Y[tr])
    return ((Xn[te] @ W).argmax(-1) == y[te]).float().mean().item()


@torch.no_grad()
def head_ablation(model, ids, mask, H, L):
    def loss_of(logits):
        return F.cross_entropy(logits[:, :-1][mask[:, 1:]].float(), ids[:, 1:][mask[:, 1:]]).item()
    base = loss_of(model(ids).logits)
    out = np.zeros((L, H))
    for l, layer in enumerate(model.gpt_neox.layers):
        dense = layer.attention.dense
        for h in range(H):
            def pre(mod, args, h=h):
                z = args[0].clone()
                hd = z.size(-1) // H
                z[..., h * hd:(h + 1) * hd] = z[..., h * hd:(h + 1) * hd].mean(0, keepdim=True)
                return (z,)
            hk = dense.register_forward_pre_hook(pre)
            try:
                out[l, h] = loss_of(model(ids).logits) - base
            finally:
                hk.remove()
    return base, out


@torch.no_grad()
def probe_checkpoint(path, fam, sets, device):
    model = GPTNeoXForCausalLM.from_pretrained(path, attn_implementation="eager").to(device).eval()
    model.requires_grad_(False)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    P = positions(fam)
    res = {"attn": {}, "clause_attn": {}, "probes": {}, "ablation": {}, "loss": {}}
    for d, (ids_np, mask_np, meta) in sets.items():
        ids = torch.as_tensor(ids_np, device=device)
        mask = torch.as_tensor(mask_np, device=device)
        o = model(ids, output_attentions=True, output_hidden_states=True)
        T = ids.size(1)
        km = {c: torch.as_tensor(v, device=device).float() for c, v in key_masks(fam, d, meta, T).items()}
        sk = f"depth{d}"
        res["attn"][sk] = {}
        for role in ("qvar", "qeq", "qval"):
            qp = P[role]
            per = {}
            for c, m in km.items():
                per[c] = torch.stack([(a[:, :, qp, :] * m[:, None, :]).sum(-1).mean(0) for a in o.attentions]).tolist()
            res["attn"][sk][role] = per
        res["clause_attn"][sk] = [clause_concepts(fam, meta, a) for a in o.attentions]

        _, hop_slot = structure(fam, d, meta)
        n = ids.size(0)
        q = meta["q_chain"]
        targets = {"answer": (torch.as_tensor(meta["vals"][np.arange(n), q, d]), 2)}
        for h in range(d + 1):
            letter = meta["names"][np.arange(n), q, d - h] - fam.id["a"]
            targets[f"hop{h}_id"] = (torch.as_tensor(letter), fam.n_letters)
            targets[f"hop{h}_val"] = (torch.as_tensor(meta["vals"][np.arange(n), q, d - h]), 2)
        res["probes"][sk] = {}
        for name, (y, ncls) in targets.items():
            y = y.to(device).long()
            res["probes"][sk][name] = [fit_probe(hs[:, P["qval"]].float(), y, ncls) for hs in o.hidden_states]
        if d == 0:
            sc = meta["slot_clause"]
            for dep in range(fam.k):
                rows_b, rows_s = np.nonzero(sc % fam.k == dep)
                if rows_b.size == 0:
                    continue
                y = torch.as_tensor(meta["vals"][rows_b, sc[rows_b, rows_s] // fam.k, dep], device=device).long()
                sep = torch.as_tensor(2 + 5 * rows_s + 4, device=device)
                rb = torch.as_tensor(rows_b, device=device)
                res["probes"].setdefault("clause_lhs_val", {})[f"depth{dep}"] = [
                    fit_probe(hs[rb, sep].float(), y, 2) for hs in o.hidden_states]
        base, abl = head_ablation(model, ids, mask, H, L)
        res["loss"][sk] = base
        res["ablation"][sk] = abl.tolist()
    return res


@torch.no_grad()
def _forward(model, ids):
    return model(ids, output_attentions=True, output_hidden_states=True)


def probe_parity_checkpoint(path, fam, sets, device):
    model = GPTNeoXForCausalLM.from_pretrained(path, attn_implementation="eager").to(device).eval()
    model.requires_grad_(False)
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    res = {"attn": {}, "probes": {}, "ablation": {}, "loss": {}}
    qp = fam.n + 1
    all_support = fam.supports[-1]
    for j, (ids_np, mask_np, _) in sets.items():
        ids = torch.as_tensor(ids_np, device=device)
        mask = torch.as_tensor(mask_np, device=device)
        o = _forward(model, ids)
        sk = fam.skills[j]
        bitpos = 1 + np.arange(fam.n)
        on = np.zeros(ids.size(1), bool)
        on[1 + fam.supports[j]] = True
        off = np.zeros(ids.size(1), bool)
        off[bitpos] = True
        off &= ~on
        m_on, m_off = torch.as_tensor(on, device=device).float(), torch.as_tensor(off, device=device).float()
        res["attn"][sk] = {
            "support": torch.stack([(a[:, :, qp, :] * m_on).sum(-1).mean(0) for a in o.attentions]).tolist(),
            "other_bits": torch.stack([(a[:, :, qp, :] * m_off).sum(-1).mean(0) for a in o.attentions]).tolist(),
            "per_bit": {int(b): torch.stack([a[:, :, qp, 1 + b].mean(0) for a in o.attentions]).tolist()
                        for b in all_support}}
        bits = ids_np[:, 1:1 + fam.n] - fam.id["0"]
        targets = {"answer": bits[:, fam.supports[j]].sum(1) % 2}
        for b in all_support:
            targets[f"bit{b}"] = bits[:, b]
        res["probes"][sk] = {name: [fit_probe(hs[:, qp].float(), torch.as_tensor(y, device=device).long(), 2)
                                    for hs in o.hidden_states] for name, y in targets.items()}
        base, abl = head_ablation(model, ids, mask, H, L)
        res["loss"][sk] = base
        res["ablation"][sk] = abl.tolist()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--n", type=int, default=1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--every", type=int, default=1, help="use every n-th checkpoint")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    assert cfg["task"] in ("lego", "parity"), "probe.py knows the LEGO and parity structures only"
    fam = make_family(cfg["task"], **cfg["task_kwargs"])
    rng = np.random.default_rng(123456)
    sets = {}
    if cfg["task"] == "parity":
        for j in range(len(fam.skills)):
            sets[j] = (*fam.sample(j, args.n, rng), None)
        probe_fn = probe_parity_checkpoint
    else:
        for d in range(fam.k):
            ids, mask, meta = fam.sample(d + int(fam.lookup), args.n, rng, meta=True)
            meta["ids"] = ids
            sets[d] = (ids, mask, meta)
        probe_fn = probe_checkpoint
    ckpts = sorted((run / "ckpt").glob("step*"), key=lambda p: int(re.sub(r"\D", "", p.name)))[::args.every]
    out = {"run": str(run), "policy": cfg["policy"], "seed": cfg["seed"], "steps": [], "ckpts": []}
    for c in ckpts:
        r = probe_fn(c, fam, sets, args.device)
        out["steps"].append(int(c.name[4:]))
        out["ckpts"].append(r)
        print(c.name, {sk: round(v, 3) for sk, v in r["loss"].items()}, flush=True)
    (run / "probe.json").write_text(json.dumps(out))


if __name__ == "__main__":
    main()
