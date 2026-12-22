from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

TOKENIZER = "allenai/gpt-neox-olmo-dolma-v1_5"


def llama_config(c: dict):
    from transformers import LlamaConfig

    expect = dict(activation_type="swiglu", layer_norm_type="rms", layer_norm_with_affine=True, include_bias=False,
                  bias_for_layer_norm=False, rope=True, alibi=False, block_type="sequential",
                  clip_qkv=None, attention_layer_norm=False, scale_logits=False, weight_tying=False,
                  norm_after=False, embedding_layer_norm=False)
    bad = {k: (c.get(k), v) for k, v in expect.items() if c.get(k) != v}
    if c.get("n_kv_heads") not in (None, c.get("n_heads")):
        bad["n_kv_heads"] = (c.get("n_kv_heads"), c.get("n_heads"))
    if c.get("multi_query_attention"):
        bad["multi_query_attention"] = (c.get("multi_query_attention"), False)
    assert not bad, f"unsupported OLMo config fields (got, expected): {bad}"
    D = c["d_model"]
    F = c["mlp_hidden_size"] // 2 if c.get("mlp_hidden_size") else c["mlp_ratio"] * D // 2
    return LlamaConfig(vocab_size=c["embedding_size"], hidden_size=D, intermediate_size=F,
                       num_hidden_layers=c["n_layers"], num_attention_heads=c["n_heads"],
                       num_key_value_heads=c["n_heads"], max_position_embeddings=c["max_sequence_length"],
                       rms_norm_eps=c["layer_norm_eps"], rope_theta=c["rope_theta"], tie_word_embeddings=False,
                       attention_bias=False, mlp_bias=False, hidden_act="silu",
                       bos_token_id=c["eos_token_id"], eos_token_id=c["eos_token_id"], pad_token_id=c["pad_token_id"])


def convert_state(sd: dict, cfg) -> dict:
    p = "model.transformer."
    sd = {k[len(p):] if k.startswith(p) else k: v for k, v in sd.items()}
    D, F = cfg.hidden_size, cfg.intermediate_size
    out = {"model.embed_tokens.weight": sd.pop("wte.weight"), "lm_head.weight": sd.pop("ff_out.weight"),
           "model.norm.weight": sd.pop("ln_f.weight")}
    for i in range(cfg.num_hidden_layers):
        b, o = f"blocks.{i}.", f"model.layers.{i}."
        q, k, v = sd.pop(b + "att_proj.weight").split(D, dim=0)
        up, gate = sd.pop(b + "ff_proj.weight").split(F, dim=0)
        out |= {o + "self_attn.q_proj.weight": q, o + "self_attn.k_proj.weight": k, o + "self_attn.v_proj.weight": v,
                o + "self_attn.o_proj.weight": sd.pop(b + "attn_out.weight"),
                o + "mlp.up_proj.weight": up, o + "mlp.gate_proj.weight": gate,
                o + "mlp.down_proj.weight": sd.pop(b + "ff_out.weight"),
                o + "input_layernorm.weight": sd.pop(b + "attn_norm.weight"),
                o + "post_attention_layernorm.weight": sd.pop(b + "ff_norm.weight")}
    assert not sd, f"unconverted OLMo weights: {sorted(sd)[:5]}"
    return {k: v.contiguous() for k, v in out.items()}


def convert(src, out, tokenizer=None, dtype=None):
    from transformers import AutoTokenizer, LlamaForCausalLM

    src, out = Path(src), Path(out)
    cfg = llama_config(json.loads((src / "config.json").read_text()))
    sd = convert_state(load_file(str(src / "model.safetensors")), cfg)
    with torch.device("meta"):
        model = LlamaForCausalLM(cfg)
    model.load_state_dict({k: v if dtype is None else v.to(dtype) for k, v in sd.items()}, assign=True, strict=True)
    model.save_pretrained(out, safe_serialization=True)
    (tokenizer or AutoTokenizer.from_pretrained(TOKENIZER)).save_pretrained(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", help="single OLMo checkpoint directory to convert")
    ap.add_argument("--out", help="destination directory for converted LlamaForCausalLM checkpoint")
    ap.add_argument("--tree", help="run dir with ckpts/step*/: converts each step into llama/step*/")
    a = ap.parse_args()
    if a.tree:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(TOKENIZER)
        root = Path(a.tree)
        for d in sorted((root / "ckpts").glob("step*"), key=lambda p: int(p.name[4:])):
            dst = root / "llama" / d.name
            if not (dst / "model.safetensors").exists():
                convert(d, dst, tok)
                print("converted", dst, flush=True)
    elif a.src and a.out:
        print("converted", convert(a.src, a.out))
    else:
        ap.error("provide either --tree or both --src and --out")


if __name__ == "__main__":
    main()
