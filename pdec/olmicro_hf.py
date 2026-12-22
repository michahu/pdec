from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any

if "SLURM_JOB_ID" in os.environ and not os.environ.get("TRITON_CACHE_DIR"):
    os.environ["TRITON_CACHE_DIR"] = os.path.join(
        os.environ.get("SLURM_TMPDIR") or tempfile.gettempdir(),
        f"pdec_triton_{os.environ['SLURM_JOB_ID']}_{os.getpid()}",
    )

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM
from transformers.activations import ACT2FN
from transformers.configuration_utils import PretrainedConfig
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

try:
    from fla.ops.gated_delta_rule import (
        chunk_gated_delta_rule as _fla_chunk_gated_delta_rule,
        fused_recurrent_gated_delta_rule as _fla_fused_recurrent_gated_delta_rule,
    )
except Exception:
    _fla_chunk_gated_delta_rule = None
    _fla_fused_recurrent_gated_delta_rule = None


@dataclass(frozen=True)
class ModelSize:
    d_model: int
    n_layers: int
    n_heads: int


MODEL_SIZES: dict[str, ModelSize] = {
    "275m": ModelSize(d_model=640, n_layers=10, n_heads=8),
    "450m": ModelSize(d_model=768, n_layers=15, n_heads=8),
    "810m": ModelSize(d_model=1024, n_layers=15, n_heads=16),
    "1.4b": ModelSize(d_model=1280, n_layers=20, n_heads=16),
    "2.7b": ModelSize(d_model=1536, n_layers=30, n_heads=16),
}
SIZES = tuple(MODEL_SIZES)

ATTENTION_EVERY = 5
HEAD_DIM = 128
N_KV_HEADS = 8
GDN_EXPAND_V = 2
FFN_MULTIPLIER = 8
NORM_EPS = 1e-6


class OlmicroConfig(PretrainedConfig):

    model_type = "olmicro"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 100352,
        hidden_size: int = 640,
        intermediate_size: int = 5120,
        num_hidden_layers: int = 10,
        num_attention_heads: int = 8,
        num_key_value_heads: int = 8,
        hidden_act: str = "silu",
        max_position_embeddings: int = 8192,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-6,
        use_cache: bool = True,
        pad_token_id: int | None = 100277,
        bos_token_id: int | None = None,
        eos_token_id: int | list[int] | None = 100257,
        tie_word_embeddings: bool = False,
        rope_parameters: dict | None = None,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        layer_types: list[str] | None = None,
        linear_num_key_heads: int | None = None,
        linear_num_value_heads: int | None = None,
        linear_key_head_dim: int | None = None,
        linear_value_head_dim: int | None = None,
        linear_a_log_min: float = 0.0,
        linear_a_log_max: float = 16.0,
        linear_dt_min: float = 0.001,
        linear_dt_max: float = 0.1,
        linear_dt_init_floor: float = 1e-4,
        linear_conv_kernel_dim: int = 4,
        linear_allow_neg_eigval: bool = True,
        embed_scale: float | None = None,
        embedding_norm_eps: float = 1e-6,
        use_attention_gate: bool = True,
        use_head_qk_norm: bool = True,
        head_dim: int = 128,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.rope_parameters = rope_parameters
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.linear_a_log_min = linear_a_log_min
        self.linear_a_log_max = linear_a_log_max
        self.linear_dt_min = linear_dt_min
        self.linear_dt_max = linear_dt_max
        self.linear_dt_init_floor = linear_dt_init_floor
        self.linear_conv_kernel_dim = linear_conv_kernel_dim
        self.linear_allow_neg_eigval = linear_allow_neg_eigval
        self.embedding_norm_eps = embedding_norm_eps
        self.use_attention_gate = use_attention_gate
        self.use_head_qk_norm = use_head_qk_norm
        self.head_dim = head_dim

        if layer_types is None:
            layer_types = ["linear_attention"] * int(num_hidden_layers)
            for i in range(int(num_hidden_layers)):
                if i % ATTENTION_EVERY == ATTENTION_EVERY - 1:
                    layer_types[i] = "full_attention"
            if "full_attention" not in layer_types:
                layer_types[-1] = "full_attention"
        self.layer_types = list(layer_types)

        self.embed_scale = math.sqrt(hidden_size) if embed_scale is None else float(embed_scale)
        self.linear_num_key_heads = num_attention_heads if linear_num_key_heads is None else linear_num_key_heads
        self.linear_num_value_heads = num_attention_heads if linear_num_value_heads is None else linear_num_value_heads
        self.linear_key_head_dim = head_dim if linear_key_head_dim is None else linear_key_head_dim
        self.linear_value_head_dim = (
            2 * self.linear_key_head_dim if linear_value_head_dim is None else linear_value_head_dim
        )

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


def build_olmicro_config(size: str, **overrides) -> OlmicroConfig:
    key = size.lower().removeprefix("allenai/").removeprefix("olmicro-").removesuffix("-base")
    if key not in MODEL_SIZES:
        raise ValueError(f"unknown Olmicro size {size!r}; expected one of {SIZES}")
    s = MODEL_SIZES[key]
    params = dict(
        vocab_size=100352,
        hidden_size=s.d_model,
        intermediate_size=FFN_MULTIPLIER * s.d_model,
        num_hidden_layers=s.n_layers,
        num_attention_heads=s.n_heads,
        num_key_value_heads=min(N_KV_HEADS, s.n_heads),
        head_dim=HEAD_DIM,
        linear_num_key_heads=s.n_heads,
        linear_num_value_heads=s.n_heads,
        linear_key_head_dim=HEAD_DIM,
        linear_value_head_dim=GDN_EXPAND_V * HEAD_DIM,
        rms_norm_eps=NORM_EPS,
        embedding_norm_eps=NORM_EPS,
        embed_scale=math.sqrt(s.d_model),
        use_attention_gate=True,
        use_head_qk_norm=True,
        tie_word_embeddings=False,
    )
    params.update(overrides)
    return OlmicroConfig(**params)


class OlmicroRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return (self.weight * hidden_states).to(input_dtype)

    def extra_repr(self) -> str:
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class OlmicroRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5, **kwargs) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        hidden_states = self.weight * hidden_states.to(input_dtype)
        if gate is not None:
            hidden_states = hidden_states * F.silu(gate.to(torch.float32))
        return hidden_states.to(input_dtype)


class OlmicroMLP(nn.Module):
    def __init__(self, config: OlmicroConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class OlmicroDynamicCache:

    is_compileable = False

    def __init__(self, config: OlmicroConfig):
        super().__init__()
        self.layer_types = list(config.layer_types)
        self.transformer_layers = [
            i for i in range(config.num_hidden_layers) if self.layer_types[i] == "full_attention"
        ]
        linear_layers = [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]
        self.last_linear_layer = linear_layers[-1] if linear_layers else -1
        self.recurrent_states: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.key_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.value_cache: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.conv_states_q: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.conv_states_k: list[torch.Tensor | None] = [None] * config.num_hidden_layers
        self.conv_states_v: list[torch.Tensor | None] = [None] * config.num_hidden_layers

    def __len__(self) -> int:
        return len(self.layer_types)

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.key_cache[layer_idx] is None:
            self.key_cache[layer_idx] = key_states
            self.value_cache[layer_idx] = value_states
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=2)
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        batch_size = beam_idx.shape[0]
        for layer_idx in range(len(self.key_cache)):
            if self.key_cache[layer_idx] is not None:
                if self.key_cache[layer_idx].shape[0] < batch_size:
                    expand_ratio = batch_size // self.key_cache[layer_idx].shape[0]
                    self.key_cache[layer_idx] = self.key_cache[layer_idx].repeat_interleave(expand_ratio, dim=0)
                    self.value_cache[layer_idx] = self.value_cache[layer_idx].repeat_interleave(expand_ratio, dim=0)
                device = self.key_cache[layer_idx].device
                self.key_cache[layer_idx] = self.key_cache[layer_idx].index_select(0, beam_idx.to(device))
                self.value_cache[layer_idx] = self.value_cache[layer_idx].index_select(0, beam_idx.to(device))
            if self.conv_states_q[layer_idx] is not None:
                if self.conv_states_q[layer_idx].shape[0] < batch_size:
                    expand_ratio = batch_size // self.conv_states_q[layer_idx].shape[0]
                    self.conv_states_q[layer_idx] = self.conv_states_q[layer_idx].repeat_interleave(expand_ratio, dim=0)
                    self.conv_states_k[layer_idx] = self.conv_states_k[layer_idx].repeat_interleave(expand_ratio, dim=0)
                    self.conv_states_v[layer_idx] = self.conv_states_v[layer_idx].repeat_interleave(expand_ratio, dim=0)
                    self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].repeat_interleave(
                        expand_ratio, dim=0
                    )
                device = self.conv_states_q[layer_idx].device
                self.conv_states_q[layer_idx] = self.conv_states_q[layer_idx].index_select(0, beam_idx.to(device))
                self.conv_states_k[layer_idx] = self.conv_states_k[layer_idx].index_select(0, beam_idx.to(device))
                self.conv_states_v[layer_idx] = self.conv_states_v[layer_idx].index_select(0, beam_idx.to(device))
                self.recurrent_states[layer_idx] = self.recurrent_states[layer_idx].index_select(0, beam_idx.to(device))

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        if not self.transformer_layers:
            return 0
        layer_idx = self.transformer_layers[0] if layer_idx not in self.transformer_layers else layer_idx
        if len(self.key_cache) <= layer_idx or self.key_cache[layer_idx] is None:
            return 0
        return self.key_cache[layer_idx].shape[-2]

    def has_previous_state(self) -> bool:
        return self.last_linear_layer >= 0 and self.conv_states_q[self.last_linear_layer] is not None

    def get_query_offset(self, layer_idx: int = 0) -> int:
        return self.get_seq_length(layer_idx)


class OlmicroShortConvolution(nn.Conv1d):
    def __init__(
        self,
        hidden_size: int,
        kernel_size: int,
        bias: bool = False,
        activation: str | None = "silu",
    ):
        super().__init__(
            in_channels=hidden_size,
            out_channels=hidden_size,
            kernel_size=kernel_size,
            groups=hidden_size,
            padding=kernel_size - 1,
            bias=bias,
        )
        self.hidden_size = hidden_size
        self.conv_kernel_size = kernel_size
        self.act_fn = ACT2FN[activation] if activation is not None else nn.Identity()

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache: torch.Tensor | None = None,
        use_precomputed: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len, dim = hidden_states.shape[-2:]
        hidden_states = hidden_states.transpose(1, 2)

        if use_precomputed and seq_len == 1 and cache is not None:
            x_with_state = torch.cat([cache, hidden_states], dim=-1)
            out = F.conv1d(x_with_state, self.weight, self.bias, padding=0, groups=dim)
            conv_state = x_with_state[:, :, 1:]
        else:
            if use_precomputed and cache is not None:
                hidden_states = torch.cat([cache, hidden_states], dim=-1)
            out = F.conv1d(hidden_states, self.weight, self.bias, padding=self.conv_kernel_size - 1, groups=dim)
            out = out[:, :, : hidden_states.shape[-1]]
            conv_state = F.pad(hidden_states, (self.conv_kernel_size - 1 - hidden_states.shape[-1], 0))
            if use_precomputed and cache is not None:
                out = out[:, :, -seq_len:]

        out = self.act_fn(out)
        return out.transpose(1, 2), conv_state


def apply_mask_to_padding_states(hidden_states: torch.Tensor, attention_mask: torch.Tensor | None) -> torch.Tensor:
    if attention_mask is not None and attention_mask.shape[1] > 1 and attention_mask.shape[0] > 1:
        dtype = hidden_states.dtype
        hidden_states = (hidden_states * attention_mask[:, :, None]).to(dtype)
    return hidden_states


def l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    inv_norm = torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
    return x * inv_norm


def torch_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)

    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )

    for i in range(sequence_length):
        q_t = query[:, :, i]
        k_t = key[:, :, i]
        v_t = value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)

        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)

    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def gdn_effective_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    normalize: bool = False,
    use_qk_l2norm: bool = True,
) -> torch.Tensor:
    B, T, H, _ = query.shape
    eye_v = torch.eye(T, device=query.device, dtype=torch.float32)[None, :, None, :].expand(B, T, H, T).contiguous()
    M, _ = torch_chunk_gated_delta_rule(
        query.float(), key.float(), eye_v, g=g.float(), beta=beta.float(),
        chunk_size=chunk_size, use_qk_l2norm_in_kernel=use_qk_l2norm,
    )
    M = M.transpose(1, 2).contiguous()
    if normalize:
        ab = M.abs()
        return ab / (ab.sum(dim=-1, keepdim=True) + 1e-12)
    return M


def _fla_hopper_bwd_blocked(device: torch.device) -> bool:
    if torch.cuda.get_device_capability(device)[0] != 9:
        return False
    import importlib.util
    if importlib.util.find_spec("tilelang") is not None:
        return False
    try:
        import re
        import triton
        m = re.match(r"^(\d+)\.(\d+)\.(\d+)", getattr(triton, "__version__", ""))
        if not m:
            return True
        ver = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        return (3, 4, 0) <= ver < (3, 7, 1)
    except Exception:
        return True


def run_chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    needs_bwd = torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value, g, beta))
    if (
        _fla_chunk_gated_delta_rule is not None
        and query.is_cuda
        and not (needs_bwd and _fla_hopper_bwd_blocked(query.device))
    ):
        return _fla_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return torch_chunk_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def run_recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if _fla_fused_recurrent_gated_delta_rule is not None and query.is_cuda:
        return _fla_fused_recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=initial_state,
            output_final_state=output_final_state,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        )
    return torch_recurrent_gated_delta_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


class OlmicroGatedDeltaNet(nn.Module):
    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.layer_idx = layer_idx
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.allow_neg_eigval = config.linear_allow_neg_eigval
        self.eps = config.rms_norm_eps

        self.q_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.key_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.g_proj = nn.Linear(self.hidden_size, self.value_dim, bias=False)
        self.o_proj = nn.Linear(self.value_dim, self.hidden_size, bias=False)

        self.q_conv1d = OlmicroShortConvolution(
            hidden_size=self.key_dim, kernel_size=self.conv_kernel_size, bias=False, activation="silu"
        )
        self.k_conv1d = OlmicroShortConvolution(
            hidden_size=self.key_dim, kernel_size=self.conv_kernel_size, bias=False, activation="silu"
        )
        self.v_conv1d = OlmicroShortConvolution(
            hidden_size=self.value_dim, kernel_size=self.conv_kernel_size, bias=False, activation="silu"
        )

        a_lo = max(float(config.linear_a_log_min), 1e-6)
        a_hi = max(float(config.linear_a_log_max), a_lo + 1e-6)
        A = torch.empty(self.num_v_heads, dtype=torch.float32).uniform_(a_lo, a_hi)
        self.A_log = nn.Parameter(torch.log(A))

        dt = torch.exp(
            torch.rand(self.num_v_heads) * (math.log(config.linear_dt_max) - math.log(config.linear_dt_min))
            + math.log(config.linear_dt_min)
        )
        dt = torch.clamp(dt, min=config.linear_dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

        self.o_norm = OlmicroRMSNormGated(self.head_v_dim, eps=1e-5)
        self.chunk_gated_delta_rule = run_chunk_gated_delta_rule
        self.recurrent_gated_delta_rule = run_recurrent_gated_delta_rule

    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_params: OlmicroDynamicCache | None = None,
        attention_mask: torch.Tensor | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        use_cache = cache_params is not None
        use_precomputed = use_cache and cache_params.has_previous_state()

        conv_state_q = cache_params.conv_states_q[self.layer_idx] if cache_params else None
        conv_state_k = cache_params.conv_states_k[self.layer_idx] if cache_params else None
        conv_state_v = cache_params.conv_states_v[self.layer_idx] if cache_params else None
        recurrent_state = cache_params.recurrent_states[self.layer_idx] if cache_params else None

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q, new_conv_state_q = self.q_conv1d(q, cache=conv_state_q, use_precomputed=use_precomputed)
        k, new_conv_state_k = self.k_conv1d(k, cache=conv_state_k, use_precomputed=use_precomputed)
        v, new_conv_state_v = self.v_conv1d(v, cache=conv_state_v, use_precomputed=use_precomputed)

        if cache_params is not None:
            cache_params.conv_states_q[self.layer_idx] = new_conv_state_q
            cache_params.conv_states_k[self.layer_idx] = new_conv_state_k
            cache_params.conv_states_v[self.layer_idx] = new_conv_state_v

        q = q.view(batch_size, seq_len, -1, self.head_k_dim)
        k = k.view(batch_size, seq_len, -1, self.head_k_dim)
        v = v.view(batch_size, seq_len, -1, self.head_v_dim)

        if self.num_v_heads > self.num_k_heads:
            expand_ratio = self.num_v_heads // self.num_k_heads
            q = q.repeat_interleave(expand_ratio, dim=2)
            k = k.repeat_interleave(expand_ratio, dim=2)

        beta = self.b_proj(hidden_states).sigmoid()
        if self.allow_neg_eigval:
            beta = beta * 2.0

        g = -self.A_log.float().exp() * F.softplus(self.a_proj(hidden_states).float() + self.dt_bias)

        if use_precomputed and seq_len == 1:
            output, new_recurrent_state = self.recurrent_gated_delta_rule(
                q, k, v, g=g, beta=beta,
                initial_state=recurrent_state, output_final_state=use_cache, use_qk_l2norm_in_kernel=True,
            )
        else:
            output, new_recurrent_state = self.chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta,
                initial_state=recurrent_state if use_precomputed else None,
                output_final_state=use_cache, use_qk_l2norm_in_kernel=True,
            )

        if cache_params is not None:
            cache_params.recurrent_states[self.layer_idx] = new_recurrent_state

        attn_weights = gdn_effective_attention(q, k, g, beta, normalize=True).to(hidden_states.dtype) if output_attentions else None

        gate = self.g_proj(hidden_states)
        output = output.reshape(-1, self.head_v_dim)
        gate = gate.reshape(-1, self.head_v_dim)
        output = self.o_norm(output, gate)
        output = output.reshape(batch_size, seq_len, -1)
        output = self.o_proj(output)
        return output, attn_weights


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class OlmicroAttention(nn.Module):

    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.scaling = self.head_dim ** -0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            config.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)

        if config.use_head_qk_norm:
            self.q_norm = OlmicroRMSNorm(self.head_dim, config.rms_norm_eps)
            self.k_norm = OlmicroRMSNorm(self.head_dim, config.rms_norm_eps)
        else:
            self.q_norm = OlmicroRMSNorm(self.num_heads * self.head_dim, config.rms_norm_eps)
            self.k_norm = OlmicroRMSNorm(self.num_key_value_heads * self.head_dim, config.rms_norm_eps)

        if config.use_attention_gate:
            self.attn_gate = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: OlmicroDynamicCache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        if self.config.use_head_qk_norm:
            query_states = query_states.view(hidden_shape).transpose(1, 2)
            key_states = key_states.view(hidden_shape).transpose(1, 2)
            value_states = value_states.view(hidden_shape).transpose(1, 2)
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)
        else:
            query_states = self.q_norm(query_states).view(hidden_shape).transpose(1, 2)
            key_states = self.k_norm(key_states).view(hidden_shape).transpose(1, 2)
            value_states = value_states.view(hidden_shape).transpose(1, 2)

        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)

        use_sdpa = (
            not output_attentions
            and getattr(self.config, "_attn_implementation", "eager") == "sdpa"
        )
        if use_sdpa:
            is_causal = attention_mask is None and query_states.shape[-2] > 1
            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                dropout_p=self.attention_dropout if self.training else 0.0,
                is_causal=is_causal,
                scale=self.scaling,
            )
            attn_output = attn_output.transpose(1, 2).contiguous()
            attn_weights = None
        else:
            attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling
            if attention_mask is not None:
                attn_weights = attn_weights + attention_mask
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)
            attn_output = torch.matmul(attn_weights, value_states).transpose(1, 2).contiguous()

        if hasattr(self, "attn_gate"):
            gate = torch.sigmoid(self.attn_gate(hidden_states).float()).to(attn_output.dtype)
            attn_output = attn_output.reshape(*input_shape, -1) * gate
        else:
            attn_output = attn_output.reshape(*input_shape, -1)

        attn_output = self.o_proj(attn_output.contiguous())
        return attn_output, (attn_weights if output_attentions else None)


class OlmicroAttentionDecoderLayer(nn.Module):
    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = OlmicroAttention(config=config, layer_idx=layer_idx)
        self.mlp = OlmicroMLP(config)
        self.input_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layer_type = "full_attention"

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: OlmicroDynamicCache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, attn_weights = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            output_attentions=output_attentions,
            **kwargs,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, attn_weights


class OlmicroLinearAttentionDecoderLayer(nn.Module):
    def __init__(self, config: OlmicroConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.mlp = OlmicroMLP(config)
        self.input_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.ffn_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_feedforward_layernorm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layer_type = "linear_attention"
        self.linear_attn = OlmicroGatedDeltaNet(config, layer_idx=layer_idx)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: OlmicroDynamicCache | None = None,
        output_attentions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, attn_weights = self.linear_attn(
            hidden_states=hidden_states,
            cache_params=past_key_values,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
        )
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.ffn_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.post_feedforward_layernorm(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states, attn_weights


def _build_4d_causal_mask(
    batch_size: int,
    q_len: int,
    kv_len: int,
    past_len: int,
    attention_mask: torch.Tensor | None,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    min_val = torch.finfo(dtype).min
    q_pos = torch.arange(past_len, past_len + q_len, device=device)[:, None]
    k_pos = torch.arange(kv_len, device=device)[None, :]
    causal = k_pos <= q_pos
    mask = torch.zeros((batch_size, 1, q_len, kv_len), dtype=dtype, device=device)
    mask = mask.masked_fill(~causal[None, None], min_val)
    if attention_mask is not None and attention_mask.ndim == 2:
        pad = (attention_mask == 0)[:, None, None, :kv_len]
        mask = mask.masked_fill(pad, min_val)
    return mask


class OlmicroPreTrainedModel(PreTrainedModel):
    config_class = OlmicroConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["OlmicroAttentionDecoderLayer", "OlmicroLinearAttentionDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_sdpa = True
    _keys_to_ignore_on_load_unexpected = [r"^mtp.*"]

    def _init_weights(self, module: nn.Module) -> None:
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, (OlmicroRMSNorm, OlmicroRMSNormGated)):
            module.weight.data.fill_(1.0)
        elif isinstance(module, OlmicroGatedDeltaNet):
            cfg = self.config
            a_lo = max(float(cfg.linear_a_log_min), 1e-6)
            a_hi = max(float(cfg.linear_a_log_max), a_lo + 1e-6)
            with torch.no_grad():
                module.A_log.copy_(torch.empty_like(module.A_log).uniform_(a_lo, a_hi).log_())
                dt = torch.exp(
                    torch.rand_like(module.dt_bias) * (math.log(cfg.linear_dt_max) - math.log(cfg.linear_dt_min))
                    + math.log(cfg.linear_dt_min)
                )
                dt = torch.clamp(dt, min=cfg.linear_dt_init_floor)
                module.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))

    @classmethod
    def _supports_default_dynamic_cache(cls) -> bool:
        return False


class OlmicroModel(OlmicroPreTrainedModel):
    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        pad_idx = config.pad_token_id if (config.pad_token_id is not None and 0 <= config.pad_token_id < config.vocab_size) else None
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, pad_idx)
        self.layers = nn.ModuleList(
            [
                OlmicroLinearAttentionDecoderLayer(config, layer_idx)
                if config.layer_types[layer_idx] == "linear_attention"
                else OlmicroAttentionDecoderLayer(config, layer_idx)
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        self.norm = OlmicroRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = None
        self.gradient_checkpointing = False
        self.embed_norm = OlmicroRMSNorm(config.hidden_size, eps=config.embedding_norm_eps)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def _update_linear_attn_mask(
        self, attention_mask: torch.Tensor | None, past_key_values: OlmicroDynamicCache | None
    ) -> torch.Tensor | None:
        linear_attn_mask = attention_mask
        if (past_key_values is not None and past_key_values.has_previous_state()) or (
            attention_mask is not None and torch.all(attention_mask == 1)
        ):
            linear_attn_mask = None
        return linear_attn_mask

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OlmicroDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> BaseModelOutputWithPast | tuple:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        output_attentions = bool(output_attentions if output_attentions is not None else self.config.output_attentions)
        output_hidden_states = bool(
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        use_cache = bool(use_cache if use_cache is not None else self.config.use_cache)
        return_dict = True if return_dict is None else return_dict

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = OlmicroDynamicCache(config=self.config)

        batch_size, seq_len, _ = inputs_embeds.shape
        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0

        hidden_states = inputs_embeds * self.config.embed_scale
        hidden_states = self.embed_norm(hidden_states)

        causal_mask = _build_4d_causal_mask(
            batch_size, seq_len, past_len + seq_len, past_len, attention_mask,
            hidden_states.dtype, hidden_states.device,
        )
        linear_attn_mask = self._update_linear_attn_mask(attention_mask, past_key_values)

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None

        for i, decoder_layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)
            layer_mask = linear_attn_mask if self.config.layer_types[i] == "linear_attention" else causal_mask
            if self.gradient_checkpointing and self.training:
                hidden_states, attn_weights = self._gradient_checkpointing_func(
                    decoder_layer.__call__, hidden_states, layer_mask, None, output_attentions
                )
            else:
                hidden_states, attn_weights = decoder_layer(
                    hidden_states,
                    attention_mask=layer_mask,
                    past_key_values=past_key_values if use_cache else None,
                    output_attentions=output_attentions,
                )
            if output_attentions:
                all_attentions = all_attentions + (attn_weights,)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(v for v in (hidden_states, past_key_values, all_hidden_states, all_attentions) if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


class OlmicroForCausalLM(OlmicroPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config: OlmicroConfig):
        super().__init__(config)
        self.model = OlmicroModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def get_decoder(self) -> nn.Module:
        return self.model

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: OlmicroDynamicCache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast | tuple:
        return_dict = True if return_dict is None else return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            output = (logits,) + tuple(
                v for v in (outputs.past_key_values, outputs.hidden_states, outputs.attentions) if v is not None
            )
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


_REGISTERED = False


def register_olmicro() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    import transformers
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    if not hasattr(transformers, "TokenizersBackend"):
        class TokenizersBackend(PreTrainedTokenizerFast):
            pass

        transformers.TokenizersBackend = TokenizersBackend

    AutoConfig.register("olmicro", OlmicroConfig, exist_ok=True)
    AutoModel.register(OlmicroConfig, OlmicroModel, exist_ok=True)
    AutoModelForCausalLM.register(OlmicroConfig, OlmicroForCausalLM, exist_ok=True)
    AutoTokenizer.register(OlmicroConfig, fast_tokenizer_class=transformers.TokenizersBackend, exist_ok=True)
    _REGISTERED = True


__all__ = [
    "ATTENTION_EVERY",
    "FFN_MULTIPLIER",
    "GDN_EXPAND_V",
    "HEAD_DIM",
    "MODEL_SIZES",
    "N_KV_HEADS",
    "NORM_EPS",
    "SIZES",
    "ModelSize",
    "OlmicroAttention",
    "OlmicroAttentionDecoderLayer",
    "OlmicroConfig",
    "OlmicroDynamicCache",
    "OlmicroForCausalLM",
    "OlmicroGatedDeltaNet",
    "OlmicroLinearAttentionDecoderLayer",
    "OlmicroMLP",
    "OlmicroModel",
    "OlmicroPreTrainedModel",
    "OlmicroRMSNorm",
    "OlmicroRMSNormGated",
    "OlmicroShortConvolution",
    "build_olmicro_config",
    "gdn_effective_attention",
    "l2norm",
    "register_olmicro",
    "run_chunk_gated_delta_rule",
    "run_recurrent_gated_delta_rule",
    "torch_chunk_gated_delta_rule",
    "torch_recurrent_gated_delta_rule",
]
