from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

from ..model_utils import Dims, LayerWeights, attn_out_proj, backbone
from ..olmicro_hf import register_olmicro
from ..tasks import make_task
from .evals import bos_id_for, c4_docs, checkpoints, is_bos_run, load_tokenizer, pad_id_for
from .formal import K, annotate, encode_dyck_seq, k_dyck, shuffle_dyck

IMP_TASKS = ["dyck_shuffle", "dyck_nested_top", "sva_simple", "sva_nounpp", "sva_rc"]


def load_eager(path, device):
    register_olmicro()
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="eager")
    return m.to(device).eval()


def _layer_out_proj_and_hd(layer, config):
    if hasattr(layer, "linear_attn"):
        return layer.linear_attn.o_proj, layer.linear_attn.head_v_dim
    if hasattr(layer, "self_attn"):
        hd = getattr(layer.self_attn, "head_dim", config.hidden_size // config.num_attention_heads)
        return layer.self_attn.o_proj, hd
    return attn_out_proj(layer), config.hidden_size // config.num_attention_heads


def _layer_types(model) -> list[str]:
    lt = getattr(model.config, "layer_types", None)
    if lt is not None:
        return list(lt)
    return ["full_attention"] * model.config.num_hidden_layers


def dyck_inputs(tok, n, T, nested, seed, bos=False, k=K):
    rng = random.Random(seed)
    bos_id = bos_id_for(tok)
    syms = [(k_dyck if nested else shuffle_dyck)(rng, T, k=k) for _ in range(n)]
    ids = torch.tensor([encode_dyck_seq(tok, s, k=k) for s in syms], dtype=torch.long)
    ann = [annotate(s, k=k, nested=nested) for s in syms]
    T_ = ids.size(1)
    i = torch.arange(T_)[:, None]
    j = torch.arange(T_)[None, :]
    causal = (j <= i)
    D = {"unmatched": torch.stack([torch.as_tensor(a["unmatched"]) for a in ann]),
         "first": (j == 0).expand(n, T_, T_), "prev": (j == i - 1).expand(n, T_, T_)}
    partner = torch.zeros(n, T_, T_, dtype=torch.bool)
    same_type = torch.zeros(n, T_, T_, dtype=torch.bool)
    top = torch.zeros(n, T_, T_, dtype=torch.bool)
    close_q = torch.zeros(n, T_, dtype=torch.bool)
    for b, a in enumerate(ann):
        cl = ~a["is_open"]
        close_q[b] = torch.as_tensor(cl)
        for q in np.flatnonzero(cl & (a["partner"] >= 0)):
            partner[b, q, a["partner"][q]] = True
        typ = torch.as_tensor(a["type"])
        same_type[b] = (typ[:, None] == typ[None, :]) & torch.as_tensor(a["is_open"])[None, :] & close_q[b][:, None]
        if nested:
            for q in np.flatnonzero(a["top"] >= 0):
                top[b, q, a["top"][q]] = True
    D["partner"], D["same_type"] = partner, same_type
    if nested:
        D["top"] = top
    qmask = {kk: torch.ones(n, T_, dtype=torch.bool) for kk in D}
    for kk in ("partner", "same_type"):
        qmask[kk] = close_q.clone()
    for kk in qmask:
        qmask[kk][:, 0] = False
    if bos:
        T1 = T_ + 1
        pad = lambda m: F.pad(m, (1, 0, 1, 0)) if m.dim() == 3 else F.pad(m, (1, 0))
        D = {kk: pad(v) for kk, v in D.items() if kk not in ("first", "prev")}
        i, j = torch.arange(T1)[:, None], torch.arange(T1)[None, :]
        D["first"], D["prev"] = (j == 0).expand(n, T1, T1), (j == i - 1).expand(n, T1, T1)
        qmask = {kk: pad(v) for kk, v in qmask.items()}
        ids, causal = F.pad(ids, (1, 0), value=bos_id), j <= i
    return ids, D, qmask, causal


def text_inputs(docs, T, n):
    seqs = [d[:T] for d in docs if len(d) >= T][:n]
    ids = torch.tensor(seqs)
    n, T_ = ids.shape
    i = torch.arange(T_)[:, None]
    j = torch.arange(T_)[None, :]
    causal = j <= i
    tq, tk = ids[:, :, None], ids[:, None, :]
    prev_k = torch.cat([torch.full((n, 1), -1), ids[:, :-1]], 1)[:, None, :]
    D = {"first": (j == 0).expand(n, T_, T_), "prev": (j == i - 1).expand(n, T_, T_),
         "self": (j == i).expand(n, T_, T_), "dup": (tk == tq) & (j < i),
         "induction": (prev_k == tq) & (j < i) & (j >= 1)}
    qmask = {k: torch.ones(n, T_, dtype=torch.bool) for k in D}
    for k in qmask:
        qmask[k][:, 0] = False
    return ids, D, qmask, causal


@torch.no_grad()
def descriptor_masses(model, ids, D, qmask, causal, bz=8):
    dev = model.device
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    ltypes = _layer_types(model)
    acc = {k: torch.zeros(L, H) for k in D}
    cnt = {k: 0.0 for k in D}
    kl = torch.zeros(L, H)
    n_kl = 0.0
    unif = causal.float() / causal.float().sum(-1, keepdim=True)
    missing_linear = False
    for s in range(0, ids.size(0), bz):
        x = ids[s:s + bz].to(dev)
        atts = model(x, output_attentions=True).attentions
        if len(atts) == L:
            att = torch.stack(atts, 1).float().cpu()
        else:
            missing_linear = True
            b, T_ = x.shape
            att = torch.full((b, L, H, T_, T_), float("nan"), dtype=torch.float32)
            full_idx = [l for l, lt in enumerate(ltypes) if lt != "linear_attention"]
            for idx_i, l in enumerate(full_idx):
                if idx_i < len(atts) and atts[idx_i] is not None:
                    att[:, l] = atts[idx_i].float().cpu()
        for k, m in D.items():
            mass = (att * m[s:s + bz, None, None].float()).sum(-1)
            q = qmask[k][s:s + bz, None, None].float()
            acc[k] += (mass * q).sum((0, 3))
            cnt[k] += q.sum().item()
        p = att.clamp_min(1e-12)
        klv = (att * (p.log() - unif.clamp_min(1e-12).log())).sum(-1)[..., 1:]
        kl += klv.sum((0, 3))
        n_kl += klv.shape[0] * klv.shape[-1]
    out = {k: (acc[k] / max(cnt[k], 1)).numpy() for k in D}
    for k, m in D.items():
        base = (unif[None] * m.float()).sum(-1)
        out[k + "_base"] = float((base * qmask[k]).sum() / qmask[k].sum().clamp(min=1))
    out["uniform_kl"] = (kl / max(n_kl, 1)).numpy()
    if missing_linear:
        for l, lt in enumerate(ltypes):
            if lt == "linear_attention":
                for k in list(D) + ["uniform_kl"]:
                    out[k][l, :] = np.nan
    return out


class HeadAblator:

    def __init__(self, model):
        self.model, self.target, self.means, self.record = model, None, {}, False
        c = model.config
        self.hds = []
        self.hooks = []
        for l, layer in enumerate(backbone(model).layers):
            proj, hd = _layer_out_proj_and_hd(layer, c)
            self.hds.append(hd)
            self.hooks.append(proj.register_forward_pre_hook(self._hook(l)))

    def _hook(self, l):
        def fn(module, args):
            x = args[0]
            if self.record:
                m = self.valid[..., None].to(x.dtype)
                self.means[l] = (x * m).sum((0, 1)) / m.sum()
            if self.target is not None and self.target[0] == l:
                h, hd = self.target[1], self.hds[l]
                x = x.clone()
                x[..., h * hd:(h + 1) * hd] = self.means[l][h * hd:(h + 1) * hd]
                return (x,) + args[1:]
        return fn

    def remove(self):
        for h in self.hooks:
            h.remove()


def pair_batch(task, dev, n=256, pad_id=1):
    items = task.items[:n]
    T = max(len(it[0]) for it in items)
    ids = torch.full((len(items), T), pad_id, dtype=torch.long)
    valid = torch.zeros(len(items), T, dtype=torch.bool)
    for r, it in enumerate(items):
        ids[r, :len(it[0])] = torch.tensor(it[0])
        valid[r, :len(it[0])] = True
    last = torch.tensor([len(it[0]) - 1 for it in items])
    g = torch.tensor([it[1] for it in items])
    b = torch.tensor([it[2] for it in items])
    return ids.to(dev), valid.to(dev), last.to(dev), g.to(dev), b.to(dev)


@torch.no_grad()
def importance(model, pair_tasks, c4_ids):
    dev = model.device
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    abl = HeadAblator(model)
    out = {}
    try:
        for name, batch in pair_tasks.items():
            ids, valid, last, g, b = batch

            def ld():
                lo = model(ids).logits.float()[torch.arange(ids.size(0), device=dev), last]
                return (lo.gather(1, g[:, None]) - lo.gather(1, b[:, None])).mean().item()
            abl.valid, abl.record, abl.target = valid, True, None
            base = ld()
            abl.record = False
            imp = np.zeros((L, H))
            for l in range(L):
                for h in range(H):
                    abl.target = (l, h)
                    imp[l, h] = base - ld()
            abl.target = None
            out["imp_" + name] = imp
            out["base_" + name] = base
        x = c4_ids.to(dev)

        def c4_loss():
            lo = model(x).logits[:, :-1].float()
            return F.cross_entropy(lo.transpose(1, 2), x[:, 1:]).item()
        abl.valid, abl.record, abl.target = torch.ones_like(x, dtype=torch.bool), True, None
        base = c4_loss()
        abl.record = False
        imp = np.zeros((L, H))
        for l in range(L):
            for h in range(H):
                abl.target = (l, h)
                imp[l, h] = c4_loss() - base
        out["imp_c4"], out["base_c4"] = imp, base
    finally:
        abl.remove()
    return out


def head_weights(model):
    c = model.config
    H, D = c.num_attention_heads, c.hidden_size
    out = []
    if c.model_type == "olmicro":
        for layer in backbone(model).layers:
            if hasattr(layer, "linear_attn"):
                la = layer.linear_attn
                Wq = la.q_proj.weight.detach().float().cpu().view(la.num_k_heads, la.head_k_dim, D)
                Wk = la.k_proj.weight.detach().float().cpu().view(la.num_k_heads, la.head_k_dim, D)
                if la.num_v_heads > la.num_k_heads:
                    rep = la.num_v_heads // la.num_k_heads
                    Wq = Wq.repeat_interleave(rep, dim=0)
                    Wk = Wk.repeat_interleave(rep, dim=0)
                Wv = la.v_proj.weight.detach().float().cpu().view(la.num_v_heads, la.head_v_dim, D)
                Wo = la.o_proj.weight.detach().float().cpu().view(D, la.num_v_heads, la.head_v_dim).permute(1, 0, 2)
                out.append((Wq, Wk, Wv, Wo))
            else:
                sa = layer.self_attn
                hd = sa.head_dim
                n_kv = c.num_key_value_heads
                rep = H // n_kv
                Wq = sa.q_proj.weight.detach().float().cpu().view(H, hd, D)
                Wk = sa.k_proj.weight.detach().float().cpu().view(n_kv, hd, D).repeat_interleave(rep, dim=0)
                Wv = sa.v_proj.weight.detach().float().cpu().view(n_kv, hd, D).repeat_interleave(rep, dim=0)
                Wo = sa.o_proj.weight.detach().float().cpu().view(D, H, hd).permute(1, 0, 2)
                out.append((Wq, Wk, Wv, Wo))
        return out
    hd = D // H
    dims = Dims(c.num_hidden_layers, H, D, hd, hd)
    for layer in backbone(model).layers:
        lw = LayerWeights(layer, dims)
        out.append(tuple(W.detach().float().cpu() for W in (lw.Wq, lw.Wk, lw.Wv, lw.Wo)))
    return out


def bilinear_cos(A1, B1, A2, B2):
    ip = ((A1 @ A2.transpose(1, 2)) * (B1 @ B2.transpose(1, 2))).sum((1, 2))
    n1 = ((A1 @ A1.transpose(1, 2)) * (B1 @ B1.transpose(1, 2))).sum((1, 2)).sqrt()
    n2 = ((A2 @ A2.transpose(1, 2)) * (B2 @ B2.transpose(1, 2))).sum((1, 2)).sqrt()
    return (ip / (n1 * n2).clamp_min(1e-12)).numpy()


def drift(ref, cur):
    rel = lambda a, b: ((a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1e-12)).numpy()
    out = {k: [] for k in ("dq", "dk", "dv", "do", "qk_cos", "ov_cos")}
    for (q0, k0, v0, o0), (q, k, v, o) in zip(ref, cur):
        out["dq"].append(rel(q, q0))
        out["dk"].append(rel(k, k0))
        out["dv"].append(rel(v, v0))
        out["do"].append(rel(o.transpose(1, 2), o0.transpose(1, 2)))
        out["qk_cos"].append(bilinear_cos(q0, k0, q, k))
        out["ov_cos"].append(bilinear_cos(o0.transpose(1, 2), v0, o.transpose(1, 2), v))
    return {k: np.stack(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default=None)
    ap.add_argument("--ref_step", type=int, default=None)
    ap.add_argument("--c4_val", default=None)
    ap.add_argument("--tokenizer", default=None, help="tokenizer name/path (default: load from checkpoint dir)")
    ap.add_argument("--n_seq", type=int, default=32)
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--no_importance", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bos", action="store_true", help="default: on for runs under runs/<recipe>_bos/")
    args = ap.parse_args()

    import os
    run = Path(args.run)
    ck = checkpoints(run)
    if args.steps:
        keep = {int(s) for s in args.steps.split(",")}
        ck = [c for c in ck if c[0] in keep]
    ref_step = ck[0][0] if args.ref_step is None else args.ref_step
    tok = load_tokenizer(ck[0][1], args.tokenizer)
    pad_id = pad_id_for(tok)
    ppt_root = os.environ.get("PDEC_PPT_ROOT") or os.environ.get("PPT_ROOT", ".")
    c4_path = args.c4_val or os.path.join(ppt_root, "data/c4_raw/c4-validation.00000-of-00008.json.gz")
    bos = args.bos or is_bos_run(run)
    print("bos:", bos, "pad_id:", pad_id)
    docs = c4_docs(c4_path, tok, 400, bos)
    sd = dyck_inputs(tok, args.n_seq, args.T, nested=False, seed=1, bos=bos)
    kd = dyck_inputs(tok, args.n_seq, args.T, nested=True, seed=2, bos=bos)
    nl = text_inputs(docs, args.T, args.n_seq)
    tasks = {n: make_task(n, tok, heldout=True, bos=bos) for n in IMP_TASKS}

    ref_model = load_eager(dict(ck)[ref_step] if ref_step in dict(ck) else run / "ckpt" / f"step{ref_step}", "cpu")
    layer_types = _layer_types(ref_model)
    ref = head_weights(ref_model)
    del ref_model
    res, base = {}, {}
    for step, d in ck:
        t0 = time.time()
        model = load_eager(d, args.device)
        row = {}
        for prefix, (ids, D, qm, causal) in (("sd_", sd), ("kd_", kd), ("nl_", nl)):
            m = descriptor_masses(model, ids, D, qm, causal)
            for k, v in m.items():
                (base if k.endswith("_base") else row)[prefix + k] = v
        if not args.no_importance:
            dev = model.device
            imp = importance(model, {n: pair_batch(t, dev, pad_id=pad_id) for n, t in tasks.items()}, nl[0][:16])
            for k, v in imp.items():
                if k.startswith("imp_"):
                    row[k] = v
                else:
                    base.setdefault(k, {})[str(step)] = v
        row.update(drift(ref, head_weights(model)))
        for k, v in row.items():
            res.setdefault(k, []).append(v)
        res.setdefault("steps", []).append(step)
        print(f"step {step} ({time.time() - t0:.0f}s)", flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    np.savez_compressed(run / "heads.npz", **{k: np.array(v) for k, v in res.items()})
    (run / "heads_meta.json").write_text(json.dumps({"ref_step": ref_step, "layer_types": layer_types,
                                                      "chance": {k: v for k, v in base.items()
                                                                 if not isinstance(v, dict)},
                                                      "baselines": {k: v for k, v in base.items() if isinstance(v, dict)},
                                                      "imp_tasks": IMP_TASKS, "T": args.T, "n_seq": args.n_seq,
                                                      "bos": bos},
                                                     indent=1, default=float))
    print("wrote", run / "heads.npz")


if __name__ == "__main__":
    main()
