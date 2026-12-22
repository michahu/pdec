from __future__ import annotations

import torch

from .forward import GraphModel, GraphParams
from .model_utils import (attn_out_proj, backbone, capture_ln_var, fill_empty_groups, frozen_norm, head_norm_scale,
                          ln_bias, position_groups)


def _ln_site(vertex, olmo2=False, var=None):
    if vertex == ("lm_head",):
        return ("lnf",)
    if vertex[1] in ("attn_out", "mlp_out"):
        return (vertex[1], vertex[0])
    if vertex[1] in ("qn", "kn"):
        per_head = (vertex[1], vertex[0], vertex[2])
        if var is not None and per_head in var:
            return per_head
        return (vertex[1], vertex[0])
    if olmo2:
        return {"q": ("qn", vertex[0]), "k": ("kn", vertex[0])}.get(vertex[1])
    if vertex[1] == "mlp":
        return ("ln2", vertex[0])
    return ("ln1", vertex[0])


def _proj_const(x, W, ln, b):
    lb = ln_bias(ln)
    return x @ W.T + (W @ lb if lb is not None else 0) + b


def _lin_ln_const(c, ln, log_var):
    return frozen_norm(c, ln, log_var.exp()[:, None])


@torch.no_grad()
def mean_ablation_init_(gm: GraphModel, gp: GraphParams, task, n_batches=8, bz=32):
    dev = gm.model.device
    sums = torch.zeros_like(gp.in_oa, dtype=torch.float32)
    counts = torch.zeros(gp.in_oa.size(0), gp.G, device=dev)
    for _ in range(n_batches):
        input_ids, _, valid, _ = task.batch(bz, dev)
        rec = {"_want": {"acts"}}
        gm(input_ids, gm.all_on(input_ids.size(0), dev), gp, record=rec)
        g = position_groups(input_ids.size(1), gp.G, dev)
        for name, i in gp.index["in_oa"].items():
            if name not in rec["acts"]:
                continue
            a = rec["acts"][name]
            for gi in range(gp.G):
                m = valid & (g == gi)[None]
                sums[i, gi] += a[m].float().sum(0)
                counts[i, gi] += m.sum()
    means = torch.stack([fill_empty_groups(s, c) for s, c in zip(sums / counts.clamp(min=1)[..., None], counts)])
    gp.in_oa.data.copy_(means)


@torch.no_grad()
def init_stage1_(gm: GraphModel, gp: GraphParams, task, n_batches=8, bz=32):
    model, dev = gm.model, gm.model.device
    batches = [task.batch(bz, dev) for _ in range(n_batches)]
    var = capture_ln_var(model, batches, gp.G)
    olmo2 = gm.lw[0].attn_post is not None and gm.lw[0].ln1 is None
    for v, i in gp.index["log_var"].items():
        site = _ln_site(v, olmo2, var)
        if site is not None:
            gp.log_var.data[i] = var[site].log()
    layers = backbone(model).layers
    seq = not gm.dims.parallel
    for v, i in gp.index["out_oa"].items():
        upto = len(layers) if v == ("lm_head",) else v[0] + (1 if seq and v[1] == "mlp" else 0)
        for l in range(upto):
            b = attn_out_proj(layers[l]).bias
            if b is not None:
                gp.out_oa.data[i] += b
    mean_ablation_init_(gm, gp, task, n_batches, bz)


@torch.no_grad()
def effective_constants(gm: GraphModel, gp: GraphParams, mask):
    dev, dtype = gp.out_oa.device, gp.out_oa.dtype
    mask_ext = torch.cat([mask.to(dev, dtype=dtype), torch.tensor([0.0, 1.0], device=dev, dtype=dtype)])
    out = {}
    for plan in [q for p in gm.plans for q in (p["mix"], p.get("mix_mlp")) if q is not None] + [gm.lm_plan]:
        verts = plan["vertices"]
        const = gp.out_oa[gp.rows("out_oa", verts, dev)].clone()
        if plan["srcs"] and gm.stage < 3:
            M = mask_ext[plan["idx"].to(dev)]
            ablated = (plan["present"].to(dev) & (M == 0)).to(dtype)
            const += torch.einsum("on,ngd->ogd", ablated, gp.in_oa[gp.rows("in_oa", plan["srcs"], dev)])
        out.update({v: const[i] for i, v in enumerate(verts)})
    return out


@torch.no_grad()
def graph_ln_log_var(gm: GraphModel, gp: GraphParams, mask, task, n_batches=8, bz=32):
    dev = gm.model.device
    gm._ln_stats = {}
    try:
        for _ in range(n_batches):
            input_ids, _, valid, _ = task.batch(bz, dev)
            gm._ln_stats["_valid"] = valid
            gm(input_ids, mask.to(dev).float()[None].expand(input_ids.size(0), -1), gp)
        stats = {k: v for k, v in gm._ln_stats.items() if k != "_valid"}
    finally:
        gm._ln_stats = None
    out = {}
    for key, acc in stats.items():
        vals = torch.tensor([acc.get(g, (0.0, 0.0))[0] / max(acc.get(g, (0.0, 0.0))[1], 1) for g in range(gp.G)])
        cnts = torch.tensor([acc.get(g, (0.0, 0.0))[1] for g in range(gp.G)])
        out[key] = fill_empty_groups(vals, cnts).clamp_min(1e-8).log().to(dev)
    return out


@torch.no_grad()
def init_stage2_(gm2: GraphModel, gp2: GraphParams, gm1: GraphModel, gp1: GraphParams, mask1, task,
                 n_batches=8, bz=32):
    const = effective_constants(gm1, gp1, mask1)
    for v, i in gp2.index["out_oa"].items():
        gp2.out_oa.data[i] = const[v]
    lv1 = graph_ln_log_var(gm1, gp1, mask1, task, n_batches, bz) if gm1.ln_mode == "real" else None
    get_lv = (lambda k: lv1[k] if k in lv1 else gp1.get("log_var", k)) if lv1 is not None else (lambda k: gp1.get("log_var", k))
    for v, i in gp2.index["log_var"].items():
        src = (v[0], "v", v[2]) if len(v) == 4 else v
        gp2.log_var.data[i] = get_lv(src)
    for (l, h), i in gp2.index["vb"].items():
        lw = gm2.lw[l]
        x = _lin_ln_const(const[(l, "v", h)], lw.ln1, get_lv((l, "v", h)))
        gp2.vb.data[i] = _proj_const(x, lw.Wv[h], lw.ln1, lw.bv[h])
    mean_ablation_init_(gm2, gp2, task, n_batches, bz)


@torch.no_grad()
def init_stage3_(gm3: GraphModel, gp3: GraphParams, gm2: GraphModel, gp2: GraphParams, mask2):
    const = effective_constants(gm2, gp2, mask2)
    for v, i in gp3.index["out_oa"].items():
        gp3.out_oa.data[i] = const[v]
    for v, i in gp3.index["log_var"].items():
        gp3.log_var.data[i] = gp2.get("log_var", v)
    for v, i in gp3.index["vb"].items():
        gp3.vb.data[i] = gp2.get("vb", v)

    def qk_const(l, h, act):
        lw = gm3.lw[l]
        W, b = (lw.Wq, lw.bq) if act == "q" else (lw.Wk, lw.bk)
        lv = gp2.get("log_var", (l, act, h))
        x = _proj_const(_lin_ln_const(const[(l, act, h)], lw.ln1, lv), W[h], lw.ln1, b[h])
        norm = lw.q_norm if act == "q" else lw.k_norm
        if norm is None:
            return x
        lv_qk = gp2.get("log_var", (l, f"{act}n", h)) if lw.ln1 is not None else lv
        return x * head_norm_scale(norm, h, gm3.dims.hd, lv_qk.exp()[:, None])

    for (l, h, _), i in gp3.index["qb"].items():
        gp3.qb.data[i] = qk_const(l, h, "q")
    for (l, h, _), i in gp3.index["kb"].items():
        gp3.kb.data[i] = qk_const(l, h, "k")
