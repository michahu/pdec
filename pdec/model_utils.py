from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "EleutherAI/pythia-160m"
SUPPORTED = ("gpt_neox", "llama", "olmo2", "olmicro")


def load_model(name=DEFAULT_MODEL, revision=None, device="cuda", dtype=torch.float32):
    from .olmicro_hf import register_olmicro
    register_olmicro()
    model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype, attn_implementation="eager")
    assert model.config.model_type in SUPPORTED, f"pdec supports {SUPPORTED}, got {model.config.model_type}"
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    return model, tokenizer


def backbone(model):
    return model.gpt_neox if model.config.model_type == "gpt_neox" else model.model


def embed(model):
    return backbone(model).embed_in if model.config.model_type == "gpt_neox" else model.model.embed_tokens


def embed_tokens_out(model, input_ids):
    x = embed(model)(input_ids)
    if model.config.model_type == "olmicro":
        x = backbone(model).embed_norm(x * model.config.embed_scale)
    return x


def embed_table(model):
    w = embed(model).weight
    if model.config.model_type == "olmicro":
        return backbone(model).embed_norm(w * model.config.embed_scale)
    return w


def layer_types(model) -> list[str]:
    lt = getattr(model.config, "layer_types", None)
    return list(lt) if lt is not None else ["full_attention"] * model.config.num_hidden_layers


def final_norm(model):
    return backbone(model).final_layer_norm if model.config.model_type == "gpt_neox" else model.model.norm


def unembed(model):
    return model.embed_out if model.config.model_type == "gpt_neox" else model.lm_head


def attn_out_proj(layer):
    if hasattr(layer, "attention"):
        return layer.attention.dense
    if hasattr(layer, "linear_attn"):
        return layer.linear_attn.o_proj
    return layer.self_attn.o_proj


@dataclass
class Dims:
    L: int
    H: int
    D: int
    hd: int
    rot: int
    parallel: bool = True
    layer_types: tuple[str, ...] | None = None
    has_attn_gate: bool = False
    head_k_dim: int = 0
    head_v_dim: int = 0

    @classmethod
    def of(cls, model):
        c = model.config
        if c.model_type == "olmicro":
            hd = c.head_dim or (c.hidden_size // c.num_attention_heads)
            assert not c.attention_bias, "olmicro attention_bias is not supported"
            assert c.num_attention_heads % c.num_key_value_heads == 0
            assert c.linear_num_value_heads == c.num_attention_heads
            assert c.num_attention_heads % c.linear_num_key_heads == 0
            return cls(
                c.num_hidden_layers,
                c.num_attention_heads,
                c.hidden_size,
                hd,
                0,
                False,
                tuple(c.layer_types),
                bool(getattr(c, "use_attention_gate", False)),
                c.linear_key_head_dim,
                c.linear_value_head_dim,
            )
        hd = c.hidden_size // c.num_attention_heads
        if c.model_type == "gpt_neox":
            assert c.use_parallel_residual, "only parallel-residual GPT-NeoX (Pythia) is supported"
            return cls(c.num_hidden_layers, c.num_attention_heads, c.hidden_size, hd, int(hd * c.rotary_pct), True)
        assert c.model_type in ("llama", "olmo2"), f"pdec supports {SUPPORTED}, got {c.model_type}"
        assert c.num_key_value_heads == c.num_attention_heads, "grouped-query attention is not supported"
        assert not c.attention_bias and not getattr(c, "mlp_bias", False)
        assert getattr(c, "rope_scaling", None) is None and getattr(c, "head_dim", hd) == hd
        return cls(c.num_hidden_layers, c.num_attention_heads, c.hidden_size, hd, hd, False)


class LayerWeights:

    def __init__(self, layer, dims: Dims):
        H, hd, D = dims.H, dims.hd, dims.D
        self.layer_type = getattr(layer, "layer_type", "full_attention")
        self.head_qk_norm = False
        self.W_gate = None
        self.linear_attn = None
        self.attn_post = self.mlp_post = self.q_norm = self.k_norm = None
        self.mlp = layer.mlp

        if hasattr(layer, "linear_attn"):
            att = layer.linear_attn
            self.linear_attn = att
            hk, hv = att.head_k_dim, att.head_v_dim
            n_k_rep = H // att.num_k_heads
            self.hk, self.hv = hk, hv
            self.Wq_gdn = att.q_proj.weight.view(att.num_k_heads, hk, D).repeat_interleave(n_k_rep, dim=0)
            self.Wk_gdn = att.k_proj.weight.view(att.num_k_heads, hk, D).repeat_interleave(n_k_rep, dim=0)
            self.Wv_gdn = att.v_proj.weight.view(H, hv, D)
            self.Wa_gdn = att.a_proj.weight
            self.Wb_gdn = att.b_proj.weight
            self.Wg_gdn = att.g_proj.weight.view(H, hv, D)
            self.Wo_gdn = att.o_proj.weight.view(D, H, hv).permute(1, 0, 2)
            K = att.conv_kernel_size
            self.conv_k = K
            self.q_conv_w = att.q_conv1d.weight.view(att.num_k_heads, hk, 1, K).repeat_interleave(n_k_rep, dim=0).reshape(H * hk, 1, K)
            self.k_conv_w = att.k_conv1d.weight.view(att.num_k_heads, hk, 1, K).repeat_interleave(n_k_rep, dim=0).reshape(H * hk, 1, K)
            self.v_conv_w = att.v_conv1d.weight
            self.A_log, self.dt_bias = att.A_log, att.dt_bias
            self.allow_neg_eigval = att.allow_neg_eigval
            self.o_norm = att.o_norm
            self.chunk_gated_delta_rule = att.chunk_gated_delta_rule
            self.ln1 = layer.input_layernorm
            self.ln2 = layer.ffn_layernorm
            self.attn_post = layer.post_attention_layernorm
            self.mlp_post = layer.post_feedforward_layernorm
            return

        if hasattr(layer, "attention"):
            att = layer.attention
            W = att.query_key_value.weight.view(H, 3, hd, D)
            b = att.query_key_value.bias.view(H, 3, hd)
            self.Wq, self.Wk, self.Wv = W[:, 0], W[:, 1], W[:, 2]
            self.bq, self.bk, self.bv = b[:, 0], b[:, 1], b[:, 2]
            self.Wo = att.dense.weight.view(D, H, hd).permute(1, 0, 2)
            self.bo = att.dense.bias
            self.scaling = att.scaling
            self.ln1, self.ln2 = layer.input_layernorm, layer.post_attention_layernorm
            return

        att = layer.self_attn
        H_kv = att.k_proj.weight.size(0) // hd
        n_rep = H // H_kv
        self.Wq = att.q_proj.weight.view(H, hd, D)
        self.Wk = att.k_proj.weight.view(H_kv, hd, D).repeat_interleave(n_rep, dim=0)
        self.Wv = att.v_proj.weight.view(H_kv, hd, D).repeat_interleave(n_rep, dim=0)
        self.bq = self.bk = self.bv = self.Wq.new_zeros(H, hd)
        self.Wo = att.o_proj.weight.view(D, H, hd).permute(1, 0, 2)
        self.bo = self.Wq.new_zeros(D)
        self.scaling = att.scaling

        if hasattr(layer, "ffn_layernorm"):
            self.ln1 = layer.input_layernorm
            self.ln2 = layer.ffn_layernorm
            self.attn_post = layer.post_attention_layernorm
            self.mlp_post = layer.post_feedforward_layernorm
            self.q_norm, self.k_norm = att.q_norm, att.k_norm
            self.head_qk_norm = att.q_norm.weight.numel() == hd
            if hasattr(att, "attn_gate"):
                self.W_gate = att.attn_gate.weight.view(H, hd, D)
        elif hasattr(layer, "post_feedforward_layernorm"):
            self.ln1 = self.ln2 = None
            self.attn_post, self.mlp_post = layer.post_attention_layernorm, layer.post_feedforward_layernorm
            self.q_norm, self.k_norm = att.q_norm, att.k_norm
        else:
            self.ln1, self.ln2 = layer.input_layernorm, layer.post_attention_layernorm


def position_groups(T, G, device):
    return torch.arange(T, device=device).clamp(max=G - 1)


def fill_empty_groups(values, counts):
    values = values.clone()
    for g in range(1, values.size(0)):
        if counts[g] == 0:
            values[g] = values[g - 1]
    return values


def rope_tables(model, T, device):
    rotary = getattr(backbone(model), "rotary_emb", None)
    if rotary is None:
        return None, None
    pos = torch.arange(T, device=device)[None]
    dummy = torch.zeros(1, T, model.config.hidden_size, device=device, dtype=model.dtype)
    cos, sin = rotary(dummy, pos)
    return cos[0], sin[0]


def apply_rope(x, cos, sin):
    if cos is None:
        return x
    rot = cos.size(-1)
    xr, xp = x[..., :rot], x[..., rot:]
    half = rot // 2
    rotated = torch.cat((-xr[..., half:], xr[..., :half]), dim=-1)
    return torch.cat((xr * cos + rotated * sin, xp), dim=-1)


def head_norm_scale(norm, h, hd, var):
    w = norm.weight if norm.weight.numel() == hd else norm.weight.view(-1, hd)[h]
    return w / (var + norm.variance_epsilon).sqrt()


def is_rms(ln):
    return not isinstance(ln, torch.nn.LayerNorm)


def norm_stat(x, ln):
    return x.pow(2).mean(-1) if is_rms(ln) else x.var(-1, unbiased=False)


def ln_bias(ln):
    if ln is None:
        return None
    return ln.weight.new_zeros(ln.weight.shape) if is_rms(ln) else ln.bias


def frozen_norm(x, ln, var):
    if ln is None:
        return x
    if is_rms(ln):
        return x / (var + ln.variance_epsilon).sqrt() * ln.weight
    return (x - x.mean(-1, keepdim=True)) / (var + ln.eps).sqrt() * ln.weight


def linear_ln(x, ln, log_var, groups, bias=True):
    if ln is None:
        return x
    var = log_var[:, groups].exp()[:, None, :, None]
    if is_rms(ln):
        return x / (var + ln.variance_epsilon).sqrt() * ln.weight
    y = (x - x.mean(-1, keepdim=True)) / (var + ln.eps).sqrt() * ln.weight
    return y + ln.bias if bias else y


def real_ln(x, ln):
    if ln is None:
        return x
    if is_rms(ln):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + ln.variance_epsilon)).to(x.dtype) * ln.weight
    return F.layer_norm(x, (x.size(-1),), ln.weight, ln.bias, ln.eps)


@torch.no_grad()
def capture_ln_var(model, batches, G):
    stats, hooks = {}, []
    current = {}
    H = model.config.num_attention_heads

    def _acc(key, var):
        g = position_groups(var.size(1), G, var.device)
        valid = current["valid"]
        acc = stats.setdefault(key, torch.zeros(G, 2, device=var.device))
        for gi in range(G):
            m = valid & (g == gi)[None]
            acc[gi, 0] += var[m].sum()
            acc[gi, 1] += m.sum()

    def hook(key):
        def fn(module, inp, out):
            var = norm_stat(inp[0].float(), module)
            if var.ndim == 2:
                _acc(key, var)
            else:
                H_in = var.size(1)
                n_rep = H // H_in
                for h in range(H):
                    _acc((*key, h), var[:, h // n_rep])
        return fn

    for l, layer in enumerate(backbone(model).layers):
        if hasattr(layer, "ffn_layernorm"):
            sites = {
                "ln1": layer.input_layernorm,
                "ln2": layer.ffn_layernorm,
                "attn_out": layer.post_attention_layernorm,
                "mlp_out": layer.post_feedforward_layernorm,
            }
            if hasattr(layer, "self_attn"):
                sites["qn"] = layer.self_attn.q_norm
                sites["kn"] = layer.self_attn.k_norm
        elif hasattr(layer, "post_feedforward_layernorm"):
            sites = {"qn": layer.self_attn.q_norm, "kn": layer.self_attn.k_norm,
                     "attn_out": layer.post_attention_layernorm, "mlp_out": layer.post_feedforward_layernorm}
        else:
            sites = {"ln1": layer.input_layernorm, "ln2": layer.post_attention_layernorm}
        for name, module in sites.items():
            hooks.append(module.register_forward_hook(hook((name, l))))
    hooks.append(final_norm(model).register_forward_hook(hook(("lnf",))))
    try:
        for input_ids, _, valid, *_ in batches:
            current["valid"] = valid
            model(input_ids)
    finally:
        for h in hooks:
            h.remove()
    return {k: fill_empty_groups(v[:, 0] / v[:, 1].clamp(min=1), v[:, 1]) for k, v in stats.items()}
