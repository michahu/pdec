from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph import (EdgeGraph, build_edge_graph, head_node, is_linear_layer, iter_sources, layer_keys, mlp_node,
                    path_node)
from .model_utils import (Dims, LayerWeights, apply_rope, backbone, embed_tokens_out, final_norm, head_norm_scale,
                          linear_ln, norm_stat, position_groups, real_ln, rope_tables, unembed)
from .olmicro_hf import gdn_effective_attention


class GraphParams(nn.Module):
    KIND_DIM = {"in_oa": "D", "out_oa": "D", "log_var": None, "vb": "hd", "qb": "hd", "kb": "hd"}

    def __init__(self, names: dict, D, hd, G, dtype=None):
        super().__init__()
        self.G, self.D, self.hd = G, D, hd
        self.index = {}
        self._row_cache = {}
        for kind, last in self.KIND_DIM.items():
            keys = list(names.get(kind, []))
            self.index[kind] = {k: i for i, k in enumerate(keys)}
            shape = (len(keys), G) + ({"D": (D,), "hd": (hd,), None: ()}[last])
            setattr(self, kind, nn.Parameter(torch.zeros(shape, dtype=dtype)))

    def rows(self, kind, keys, device=None):
        device = device if device is not None else getattr(self, kind).device
        ck = (kind, tuple(keys), str(device))
        if ck not in self._row_cache:
            self._row_cache[ck] = torch.tensor([self.index[kind][k] for k in keys], dtype=torch.long, device=device)
        return self._row_cache[ck]

    def save(self, path, **extra):
        names = {kind: list(idx) for kind, idx in self.index.items()}
        torch.save({"names": names, "D": self.D, "hd": self.hd, "G": self.G,
                    "state_dict": {k: v.detach().cpu() for k, v in self.state_dict().items()}, **extra}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        obj = torch.load(path, map_location="cpu", weights_only=False)
        sd = obj["state_dict"]
        dtype = next(iter(sd.values())).dtype if sd else None
        gp = cls(obj["names"], obj["D"], obj["hd"], obj["G"], dtype=dtype)
        gp.load_state_dict(sd)
        return gp.to(device), obj

    def get(self, kind, key):
        return getattr(self, kind)[self.index[kind][key]]


class GraphModel:
    def __init__(self, model, config, stage, ln_mode="linear", G=2):
        assert stage in (1, 2, 3)
        assert stage == 1 or ln_mode == "linear", "stages 2/3 need linearised LayerNorm"
        self.model, self.config, self.stage, self.ln_mode, self.G = model, config, stage, ln_mode, G
        self.checkpoint_layers = False
        self.mlp_norms_exact = model.config.model_type != "gpt_neox"
        self.dims = Dims.of(model)
        self.lw = [LayerWeights(layer, self.dims) for layer in backbone(model).layers]
        L, H = self.dims.L, self.dims.H
        assert layer_keys(config) == list(range(L))

        keys = []
        if stage in (1, 2):
            for l in range(L):
                c = config[l]
                opt_acts = ("q", "k", "g") if "g" in c else ("q", "k")
                keys += [(l, a, h, s) for a in opt_acts for h in range(H) for s in c[a][h]]
                keys += [(l, "v", h, s) for h in range(H) for s in c["v"][h] if s != "bias"]
                keys += [(l, "mlp", s) for s in c["mlp"]]
            keys += [("lm_head", s) for s in config["lm_head"]]
        else:
            keys = [(l, h, *t) for l in range(L) for h in range(H) for t in config[l]["qk"][h]]
        self.param_keys = keys
        self.param_index = {k: i for i, k in enumerate(keys)}
        self.n_params = len(keys)
        self.ABSENT, self.ONE = self.n_params, self.n_params + 1
        self.graph: EdgeGraph | None = build_edge_graph(config, stage, self.param_index, H) if stage < 3 else None
        self.names = self._param_names()
        self._build_plans()


    def _vertices(self, l):
        H = self.dims.H
        c = self.config[l]
        has_g = "g" in c
        if is_linear_layer(c):
            acts = ("q", "k", "v", "g") if has_g else ("q", "k", "v")
            return [(l, a, h) for a in acts for h in range(H)] + [(l, "mlp")]
        if self.stage == 1:
            acts = ("q", "k", "v", "g") if has_g else ("q", "k", "v")
            return [(l, a, h) for a in acts for h in range(H)] + [(l, "mlp")]
        if self.stage == 2:
            acts = ("q", "k", "g") if has_g else ("q", "k")
            return [(l, a, h) for a in acts for h in range(H)] + [(l, "mlp")]
        return ([(l, "g", h) for h in range(H)] if has_g else []) + [(l, "mlp")]

    def _param_names(self):
        L, H, c = self.dims.L, self.dims.H, self.config
        sources = ["wte"] + sorted({s for s in iter_sources(c) if s not in ("wte", "bias")})
        out_vertices = [v for l in range(L) for v in self._vertices(l)] + [("lm_head",)]
        names = {"in_oa": sources, "out_oa": out_vertices}
        post = [(l, k) for l in range(L) if self.lw[l].attn_post is not None for k in ("attn_out", "mlp_out")]
        qk_extra = [
            (l, a, h)
            for l in range(L)
            if self.lw[l].q_norm is not None and self.lw[l].ln1 is not None
            for a in ("qn", "kn")
            for h in range(H)
        ]
        if self.stage == 1:
            names["log_var"] = out_vertices + qk_extra + post
        else:
            lv = []
            for l in range(L):
                has_g = "g" in c[l]
                if is_linear_layer(c[l]):
                    acts = ("q", "k", "v", "g") if has_g else ("q", "k", "v")
                    lv += [(l, a, h) for a in acts for h in range(H)]
                else:
                    acts = ("q", "k", "g") if has_g else ("q", "k")
                    lv += [(l, a, h) for a in acts for h in range(H)]
                    lv += [(l, "v", h, p) for h in range(H) for p in c[l]["v"][h] if p != "bias"]
                lv.append((l, "mlp"))
            lv += [("lm_head",)] + qk_extra + post
            names["log_var"] = lv
            names["vb"] = [
                (l, h) for l in range(L) if not is_linear_layer(c[l]) for h in range(H) if "bias" in c[l]["v"][h]
            ]
        if self.stage == 3:
            names["qb"] = [
                (l, h, k) for l in range(L) if not is_linear_layer(c[l]) for h in range(H) for k in c[l]["k"][h] + ["bias"]
            ]
            names["kb"] = [
                (l, h, q) for l in range(L) if not is_linear_layer(c[l]) for h in range(H) for q in c[l]["q"][h] + ["bias"]
            ]
        return names

    def make_params(self, device=None, dtype=None):
        gp = GraphParams(self.names, self.dims.D, self.dims.hd, self.G,
                         dtype=dtype if dtype is not None else self.model.dtype)
        return gp.to(device if device is not None else self.model.device)

    def _mix_plan(self, vertices, lists):
        srcs = []
        for lst in lists:
            srcs += [s for s in lst if s not in srcs]
        idx = torch.full((len(vertices), len(srcs)), self.ABSENT, dtype=torch.long)
        for o, (v, lst) in enumerate(zip(vertices, lists)):
            for s in lst:
                n = srcs.index(s)
                if self.stage == 3:
                    idx[o, n] = self.ONE
                elif v == ("lm_head",):
                    idx[o, n] = self.param_index[("lm_head", s)]
                elif v[1] == "mlp":
                    idx[o, n] = self.param_index[(v[0], "mlp", s)]
                else:
                    idx[o, n] = self.param_index[(v[0], v[1], v[2], s)]
        return dict(vertices=vertices, srcs=srcs, idx=idx, present=(idx != self.ABSENT))

    def _build_plans(self):
        L, H, c = self.dims.L, self.dims.H, self.config
        self.plans = []
        for l in range(L):
            verts = self._vertices(l)
            if not self.dims.parallel:
                verts = [v for v in verts if v[1] != "mlp"]
            lists = [c[l]["mlp"] if v[1] == "mlp" else c[l][v[1]][v[2]] for v in verts]
            plan = {"mix": self._mix_plan(verts, lists)}
            if not self.dims.parallel:
                plan["mix_mlp"] = self._mix_plan([(l, "mlp")], [c[l]["mlp"]])
            if not is_linear_layer(c[l]):
                if self.stage >= 2:
                    vedges = [(h, p) for h in range(H) for p in c[l]["v"][h] if p != "bias"]
                    plan["vedges"] = vedges
                    plan["v_idx"] = torch.tensor([self.param_index[(l, "v", h, p)] if self.stage == 2 else self.ONE
                                                  for h, p in vedges], dtype=torch.long)
                    plan["v_heads"] = torch.tensor([h for h, _ in vedges], dtype=torch.long)
                    plan["vb_heads"] = [h for h in range(H) if "bias" in c[l]["v"][h]]
                if self.stage == 3:
                    plan["qk"] = {}
                    for h in range(H):
                        terms = c[l]["qk"][h]
                        if not terms and not c[l]["v"][h]:
                            continue
                        qs, ks = c[l]["q"][h], c[l]["k"][h]
                        nq, nk = len(qs), len(ks)
                        block, pidx = [], []
                        for t in terms:
                            qi, ki, part = t
                            pp = 0 if part == "rot" else 1
                            if qi != "bias" and ki != "bias":
                                b = pp * nq * nk + qs.index(qi) * nk + ks.index(ki)
                            elif qi == "bias" and ki != "bias":
                                b = 2 * nq * nk + pp * nk + ks.index(ki)
                            elif qi != "bias":
                                b = 2 * nq * nk + 2 * nk + pp * nq + qs.index(qi)
                            else:
                                b = 2 * nq * nk + 2 * nk + 2 * nq + pp
                            block.append(b)
                            pidx.append(self.param_index[(l, h, *t)])
                        plan["qk"][h] = dict(qs=qs, ks=ks, block=torch.tensor(block, dtype=torch.long),
                                             pidx=torch.tensor(pidx, dtype=torch.long), terms=[tuple(t) for t in terms])
            self.plans.append(plan)
        self.lm_plan = self._mix_plan([("lm_head",)], [c["lm_head"]])


    def _mix(self, plan, masks_ext, acts, gp, groups):
        dev = masks_ext.device
        O = len(plan["vertices"])
        out_oa = gp.out_oa[gp.rows("out_oa", plan["vertices"], dev)][:, groups]
        if not plan["srcs"]:
            B = masks_ext.size(0)
            return out_oa[:, None].expand(O, B, *out_oa.shape[1:])
        M = masks_ext[:, plan["idx"].to(dev)]
        A = torch.stack([acts[s] for s in plan["srcs"]])
        x = torch.einsum("bon,nbtd->obtd", M, A)
        if self.stage < 3:
            P = plan["present"].to(dev, dtype=M.dtype)
            oa_in = gp.in_oa[gp.rows("in_oa", plan["srcs"], dev)][:, groups]
            w_grad = (1 - M) * (M < 1e-3).to(M.dtype) * P
            w_nograd = (1 - M) * (M >= 1e-3).to(M.dtype) * P
            x = x + torch.einsum("bon,ntd->obtd", w_grad, oa_in) + torch.einsum("bon,ntd->obtd", w_nograd, oa_in.detach())
        return x + out_oa[:, None]

    def _capture(self, var, keys, groups):
        stats = getattr(self, "_ln_stats", None)
        if stats is None:
            return
        valid = stats["_valid"]
        for gi in range(int(groups.max()) + 1):
            m = (valid & (groups == gi)[None]).float()
            s, n = (var * m).sum((1, 2)), m.sum()
            for o, key in enumerate(keys):
                acc = stats.setdefault(key, {})
                acc[gi] = (acc.get(gi, (0.0, 0.0))[0] + s[o].item(), acc.get(gi, (0.0, 0.0))[1] + n.item())

    def _ln(self, x, ln, gp, keys, groups, bias=True):
        if ln is None:
            return x
        if self.ln_mode == "real":
            self._capture(norm_stat(x.detach().float(), ln), keys, groups)
            return real_ln(x, ln)
        return linear_ln(x, ln, gp.log_var[gp.rows("log_var", keys, x.device)], groups, bias=bias)

    def _frozen_var(self, gp, keys, groups, dev):
        return gp.log_var[gp.rows("log_var", keys, dev)][:, groups].exp()

    def _post_norm(self, x, norm, key, gp, groups, exact=False):
        if norm is None:
            return x
        if self.ln_mode == "real" or exact:
            assert exact or self.stage == 1, "real post-sublayer norms need the whole sublayer output (stage 1)"
            ms = x.sum(0).float().pow(2).mean(-1)
            self._capture(ms.detach()[None], [key], groups)
            return (x.float() * torch.rsqrt(ms + norm.variance_epsilon)[None, :, :, None]).to(x.dtype) * norm.weight
        var = self._frozen_var(gp, [key], groups, x.device)[0]
        return x * (norm.weight / (var[:, None] + norm.variance_epsilon).sqrt())

    def _qk_norm(self, x, norm, l, act, gp, groups):
        if norm is None:
            return x
        lw = self.lw[l]
        H, hd = x.size(1), x.size(-1)
        key_act = f"{act}n" if lw.ln1 is not None else act
        keys = [(l, key_act, h) for h in range(H)]
        w = norm.weight[None, None, None, :] if lw.head_qk_norm else norm.weight.view(H, hd)[None, :, None, :]
        if self.ln_mode == "real":
            if lw.head_qk_norm:
                ms = x.float().pow(2).mean(-1)
                self._capture(ms.detach().transpose(0, 1), keys, groups)
                return (x.float() * torch.rsqrt(ms + norm.variance_epsilon)[..., None]).to(x.dtype) * w
            ms = x.float().pow(2).mean((1, 3))
            self._capture(ms.detach()[None].expand(H, -1, -1), keys, groups)
            return (x.float() * torch.rsqrt(ms + norm.variance_epsilon)[:, None, :, None]).to(x.dtype) * w
        var = self._frozen_var(gp, keys, groups, x.device)
        return x * (w / (var[None, :, :, None] + norm.variance_epsilon).sqrt())

    @staticmethod
    def _softmax(scores, causal):
        return scores.masked_fill(~causal, float("-inf")).softmax(-1)

    def _value_paths(self, l, plan, probs, masks_ext, acts, gp, groups, gate=None):
        lw, dev = self.lw[l], masks_ext.device
        vedges = plan["vedges"]
        if vedges:
            heads = plan["v_heads"].to(dev)
            M = masks_ext[:, plan["v_idx"].to(dev)].T[:, :, None, None]
            A = torch.stack([acts[p] for _, p in vedges])
            x = M * A
            if self.stage == 2:
                oa = gp.in_oa[gp.rows("in_oa", [p for _, p in vedges], dev)][:, groups][:, None]
                x = x + (1 - M) * (M < 1e-3).to(M.dtype) * oa + (1 - M) * (M >= 1e-3).to(M.dtype) * oa.detach()
            x = self._ln(x, lw.ln1, gp, [(l, "v", h, p) for h, p in vedges], groups, bias=False)
            v = torch.einsum("ebtd,ejd->ebtj", x, lw.Wv[heads])
            z = torch.einsum("beij,ebjd->ebid", probs[:, heads], v)
            if gate is not None:
                z = z * gate[:, heads].transpose(0, 1)
            out = self._post_norm(torch.einsum("ebtj,edj->ebtd", z, lw.Wo[heads]), lw.attn_post, (l, "attn_out"),
                                  gp, groups)
            for e, (h, p) in enumerate(vedges):
                acts[path_node(l, h, p)] = out[e]
        if plan["vb_heads"]:
            hb = plan["vb_heads"]
            vb = gp.vb[gp.rows("vb", [(l, h) for h in hb], dev)][:, groups]
            z = torch.einsum("bhij,hjd->hbid", probs[:, hb], vb)
            if gate is not None:
                z = z * gate[:, hb].transpose(0, 1)
            out = self._post_norm(torch.einsum("hbtj,hdj->hbtd", z, lw.Wo[hb]), lw.attn_post, (l, "attn_out"),
                                  gp, groups)
            for i, h in enumerate(hb):
                acts[path_node(l, h, "bias")] = out[i]

    def _qk_scores_stage3(self, l, h, hp, acts, gp, groups, cos, sin, B, T, record):
        lw, dims, dev = self.lw[l], self.dims, groups.device
        rot = dims.rot

        def project(names, W, act, norm):
            if not names:
                return acts["wte"].new_zeros(0, B, T, dims.hd)
            key = (l, act, h)
            x = torch.stack([acts[s] for s in names])
            x = self._ln(x, lw.ln1, gp, [key] * len(names), groups, bias=False)
            y = torch.einsum("nbtd,jd->nbtj", x, W[h])
            if norm is not None:
                qk_key = (l, f"{act}n", h) if lw.ln1 is not None else key
                y = y * head_norm_scale(norm, h, dims.hd, self._frozen_var(gp, [qk_key], groups, dev)[0][:, None])
            return apply_rope(y, cos, sin)

        Q = project(hp["qs"], lw.Wq, "q", lw.q_norm)
        K = project(hp["ks"], lw.Wk, "k", lw.k_norm)
        qb = apply_rope(gp.qb[gp.rows("qb", [(l, h, k) for k in hp["ks"] + ["bias"]], dev)][:, groups], cos, sin)
        kb = apply_rope(gp.kb[gp.rows("kb", [(l, h, q) for q in hp["qs"] + ["bias"]], dev)][:, groups], cos, sin)
        nq, nk = Q.size(0), K.size(0)
        r, p = slice(0, rot), slice(rot, None)
        blocks = [
            torch.einsum("qbid,kbjd->qkbij", Q[..., r], K[..., r]).reshape(nq * nk, B, T, T),
            torch.einsum("qbid,kbjd->qkbij", Q[..., p], K[..., p]).reshape(nq * nk, B, T, T),
            torch.einsum("kid,kbjd->kbij", qb[:nk, :, r], K[..., r]),
            torch.einsum("kid,kbjd->kbij", qb[:nk, :, p], K[..., p]),
            torch.einsum("qbid,qjd->qbij", Q[..., r], kb[:nq, :, r]),
            torch.einsum("qbid,qjd->qbij", Q[..., p], kb[:nq, :, p]),
            torch.einsum("id,jd->ij", qb[nk, :, r], kb[nq, :, r]).expand(1, B, T, T),
            torch.einsum("id,jd->ij", qb[nk, :, p], kb[nq, :, p]).expand(1, B, T, T),
        ]
        terms = torch.cat(blocks)[hp["block"].to(dev)] * lw.scaling
        if record is not None and "terms" in record.get("_want", ()):
            record[("terms", l, h)] = (hp["terms"], terms.detach())
        return terms

    def __call__(self, input_ids, masks, gp: GraphParams, attn_override=None, record=None, mlp_override=None):
        model, dims = self.model, self.dims
        B, T = input_ids.shape
        dev = input_ids.device
        groups = position_groups(T, self.G, dev)
        cos, sin = rope_tables(model, T, dev)
        causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
        acts = {"wte": embed_tokens_out(model, input_ids)}
        masks = masks.to(acts["wte"].dtype)
        masks_ext = torch.cat([masks, masks.new_zeros(B, 1), masks.new_ones(B, 1)], dim=1)
        want = record.get("_want", ()) if record is not None else ()
        ckpt = (self.checkpoint_layers and self.stage == 1 and torch.is_grad_enabled() and not attn_override
                and record is None and not mlp_override and getattr(self, "_ln_stats", None) is None)
        for l in range(dims.L):
            if ckpt:
                self._layer_checkpointed(l, masks_ext, acts, gp, groups, cos, sin, causal, B, T)
            else:
                self._layer(l, masks_ext, acts, gp, groups, cos, sin, causal, B, T, attn_override, record, want,
                            mlp_override)

        X = self._mix(self.lm_plan, masks_ext, acts, gp, groups)
        Y = self._ln(X, final_norm(model), gp, [("lm_head",)], groups)
        if "acts" in want:
            record["acts"] = {k: v.detach() for k, v in acts.items()}
        return unembed(model)(Y[0])

    def _layer_checkpointed(self, l, masks_ext, acts, gp, groups, cos, sin, causal, B, T):
        from torch.utils.checkpoint import checkpoint
        plan = self.plans[l]
        produced = [head_node(l, h) for h in range(self.dims.H)] + ([mlp_node(l)] if self.config[l]["mlp"] else [])
        need = sorted({s for p in (plan["mix"], plan.get("mix_mlp")) if p for s in p["srcs"]} - set(produced))

        def body(masks_ext, *xs):
            local = dict(zip(need, xs))
            self._layer(l, masks_ext, local, gp, groups, cos, sin, causal, B, T, None, None, (), None)
            return tuple(local[k] for k in produced)

        acts.update(zip(produced, checkpoint(body, masks_ext, *[acts[s] for s in need], use_reentrant=False)))

    def _layer_gdn(self, l, masks_ext, acts, gp, groups, B, T, attn_override, record, want, mlp_override):
        dims, lw, plan, H = self.dims, self.lw[l], self.plans[l], self.dims.H
        c = self.config[l]
        X = self._mix(plan["mix"], masks_ext, acts, gp, groups)
        verts = plan["mix"]["vertices"]
        has_g = "g" in c
        nh = 4 if has_g else 3
        Y = self._ln(X[:nh * H], lw.ln1, gp, verts[:nh * H], groups).view(nh, H, B, T, dims.D)
        Y_q, Y_k, Y_v = Y[0], Y[1], Y[2]
        Y_g = Y[3] if has_g else Y[2]
        hv, K = lw.hv, lw.conv_k

        def conv_silu(x_bthc, w):
            u = x_bthc.reshape(B, T, -1).transpose(1, 2)
            u = F.conv1d(u, w, None, padding=K - 1, groups=u.size(1))[:, :, :T]
            return F.silu(u).transpose(1, 2).reshape(B, T, H, -1)

        q = conv_silu(torch.einsum("hbtd,hkd->bthk", Y_q, lw.Wq_gdn), lw.q_conv_w)
        k = conv_silu(torch.einsum("hbtd,hkd->bthk", Y_k, lw.Wk_gdn), lw.k_conv_w)
        v = conv_silu(torch.einsum("hbtd,hvd->bthv", Y_v, lw.Wv_gdn), lw.v_conv_w)
        beta = torch.einsum("hbtd,hd->bth", Y_k, lw.Wb_gdn).sigmoid()
        if lw.allow_neg_eigval:
            beta = beta * 2.0
        g = -lw.A_log.float().exp() * F.softplus(torch.einsum("hbtd,hd->bth", Y_k, lw.Wa_gdn).float() + lw.dt_bias)
        gate = torch.einsum("hbtd,hvd->bthv", Y_g, lw.Wg_gdn)

        has_ov = bool(attn_override) and any(ol == l for ol, _ in attn_override)
        if has_ov or "probs" in want:
            M = gdn_effective_attention(q, k, g, beta, normalize=False)
            probs = M.abs() / (M.abs().sum(dim=-1, keepdim=True) + 1e-12)
            if has_ov:
                M_eff = M.clone()
                for (ol, oh), val in attn_override.items():
                    if ol == l:
                        M_eff[:, oh] = val(l, oh, probs[:, oh]) if callable(val) else val.to(M_eff.dtype)
                core_out = torch.einsum("bhij,bjhd->bihd", M_eff, v.float()).to(q.dtype)
            else:
                core_out, _ = lw.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
            if "probs" in want:
                record[("probs", l)] = probs.detach()
        else:
            core_out, _ = lw.chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)

        y = lw.o_norm(core_out.reshape(-1, hv), gate.reshape(-1, hv)).reshape(B, T, H, hv)
        out = self._post_norm(torch.einsum("bthv,hdv->hbtd", y, lw.Wo_gdn), lw.attn_post, (l, "attn_out"), gp, groups)
        for h in range(H):
            acts[head_node(l, h)] = out[h]

        self._mlp_block(l, X, verts, masks_ext, acts, gp, groups, mlp_override)

    def _mlp_block(self, l, X, verts, masks_ext, acts, gp, groups, mlp_override):
        c, lw, plan = self.config[l], self.lw[l], self.plans[l]
        if c["mlp"]:
            if self.dims.parallel:
                Xm, vm = X[-1:], verts[-1:]
            else:
                Xm, vm = self._mix(plan["mix_mlp"], masks_ext, acts, gp, groups), [(l, "mlp")]
            Y2 = real_ln(Xm, lw.ln2) if self.mlp_norms_exact else self._ln(Xm, lw.ln2, gp, vm, groups)
            acts[mlp_node(l)] = lw.mlp(Y2[0])
            if mlp_override and l in mlp_override:
                acts[mlp_node(l)] = mlp_override[l](acts[mlp_node(l)])
            if lw.mlp_post is not None:
                acts[mlp_node(l)] = self._post_norm(acts[mlp_node(l)][None], lw.mlp_post, (l, "mlp_out"), gp, groups,
                                                    exact=True)[0]

    def _layer(self, l, masks_ext, acts, gp, groups, cos, sin, causal, B, T, attn_override, record, want,
               mlp_override):
        c = self.config[l]
        if is_linear_layer(c):
            return self._layer_gdn(l, masks_ext, acts, gp, groups, B, T, attn_override, record, want, mlp_override)

        dims, lw, plan, H, dev = self.dims, self.lw[l], self.plans[l], self.dims.H, groups.device
        has_g = "g" in c
        X = self._mix(plan["mix"], masks_ext, acts, gp, groups)
        verts = plan["mix"]["vertices"]

        gate = None
        if self.stage == 3:
            if has_g and lw.W_gate is not None:
                Yg = self._ln(X[:H], lw.ln1, gp, verts[:H], groups)
                gate = torch.sigmoid(torch.einsum("hbtd,hjd->bhtj", Yg, lw.W_gate).float()).to(Yg.dtype)
            scores = []
            for h in range(H):
                if h in plan["qk"]:
                    terms = self._qk_scores_stage3(l, h, plan["qk"][h], acts, gp, groups, cos, sin, B, T, record)
                    M = masks_ext[:, plan["qk"][h]["pidx"].to(dev)]
                    scores.append(torch.einsum("bn,nbij->bij", M, terms))
                else:
                    scores.append(acts["wte"].new_zeros(B, T, T))
            probs = self._softmax(torch.stack(scores, 1), causal)
        else:
            nh = (3 if self.stage == 1 else 2) + (1 if has_g else 0)
            Y = self._ln(X[:nh * H], lw.ln1, gp, verts[:nh * H], groups).view(nh, H, B, T, dims.D)
            q = torch.einsum("hbtd,hjd->bhtj", Y[0], lw.Wq) + lw.bq[None, :, None, :]
            k = torch.einsum("hbtd,hjd->bhtj", Y[1], lw.Wk) + lw.bk[None, :, None, :]
            q = self._qk_norm(q, lw.q_norm, l, "q", gp, groups)
            k = self._qk_norm(k, lw.k_norm, l, "k", gp, groups)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
            probs = self._softmax(q @ k.transpose(-1, -2) * lw.scaling, causal)
            if has_g and lw.W_gate is not None:
                Yg = Y[-1]
                gate = torch.sigmoid(torch.einsum("hbtd,hjd->bhtj", Yg, lw.W_gate).float()).to(q.dtype)

        if attn_override:
            probs = probs.clone()
            for (ol, oh), val in attn_override.items():
                if ol == l:
                    probs[:, oh] = val(l, oh, probs[:, oh]) if callable(val) else val
        if "probs" in want:
            record[("probs", l)] = probs.detach()

        if self.stage == 1:
            v = torch.einsum("hbtd,hjd->bhtj", Y[2], lw.Wv) + lw.bv[None, :, None, :]
            z = probs @ v
            if gate is not None:
                z = z * gate
            out = self._post_norm(torch.einsum("bhtj,hdj->hbtd", z, lw.Wo), lw.attn_post, (l, "attn_out"),
                                  gp, groups)
            for h in range(H):
                acts[head_node(l, h)] = out[h]
        else:
            self._value_paths(l, plan, probs, masks_ext, acts, gp, groups, gate=gate)

        self._mlp_block(l, X, verts, masks_ext, acts, gp, groups, mlp_override)


    def all_on(self, bz, device):
        return torch.ones(bz, self.n_params, device=device)

    def pruned_config(self, mask):
        from copy import deepcopy
        keep = {k for k, m in zip(self.param_keys, mask.tolist()) if m == 1}
        c = deepcopy(self.config)
        L, H = self.dims.L, self.dims.H
        if self.stage == 3:
            for l in range(L):
                for h in range(H):
                    c[l]["qk"][h] = [t for t in c[l]["qk"][h] if (l, h, *t) in keep]
            return c
        for l in range(L):
            opt_acts = ("q", "k", "g") if "g" in c[l] else ("q", "k")
            for a in opt_acts:
                for h in range(H):
                    c[l][a][h] = [s for s in c[l][a][h] if (l, a, h, s) in keep]
            for h in range(H):
                c[l]["v"][h] = [s for s in c[l]["v"][h] if s == "bias" or (l, "v", h, s) in keep]
            c[l]["mlp"] = [s for s in c[l]["mlp"] if (l, "mlp", s) in keep]
        c["lm_head"] = [s for s in c["lm_head"] if ("lm_head", s) in keep]
        if self.stage == 2:
            while True:
                changed = False
                read = set(iter_sources(c))
                for l in range(L):
                    lin = is_linear_layer(c[l])
                    for h in range(H):
                        if lin:
                            if c[l]["v"][h] and head_node(l, h) not in read:
                                for a in ("q", "k", "v") + (("g",) if "g" in c[l] else ()):
                                    c[l][a][h] = []
                                changed = True
                        else:
                            nv = [p for p in c[l]["v"][h] if path_node(l, h, p) in read]
                            if nv != c[l]["v"][h]:
                                c[l]["v"][h] = nv
                                changed = True
                            if not c[l]["v"][h]:
                                for a in ("q", "k") + (("g",) if "g" in c[l] else ()):
                                    if c[l][a][h]:
                                        c[l][a][h] = []
                                        changed = True
                if not changed:
                    break
        return c
