from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from pdec.olmicro_hf import OlmicroConfig, OlmicroForCausalLM, build_olmicro_config, register_olmicro

OLMICRO_GROUPS: dict[str, Callable[[str], bool]] = {
    "embed": lambda n: n.startswith("model.embed_tokens.") or n.startswith("model.embed_norm."),
    "unembed": lambda n: n.startswith("lm_head."),
    "deltanet": lambda n: ".linear_attn." in n,
    "attn": lambda n: ".self_attn." in n,
    "mlp": lambda n: ".mlp." in n,
    "ln": lambda n: "layernorm" in n or n.startswith("model.norm."),
}

ALL_GROUPS = tuple(OLMICRO_GROUPS.keys())

ARM_GROUPS: dict[str, tuple[str, ...]] = {
    "c4_only": (),
    "shuff_dyck500_c4": ALL_GROUPS,
    "r_sd500_blocks": ("deltanet", "attn", "mlp", "ln"),
    "r_sd500_mlp": ("mlp",),
    "r_sd500_deltanet": ("deltanet",),
    "r_sd500_attn": ("attn",),
    "rand500_c4": ALL_GROUPS,
}


def classify_olmicro_param(name: str) -> str:
    hits = [g for g, fn in OLMICRO_GROUPS.items() if fn(name)]
    if len(hits) != 1:
        raise ValueError(f"Parameter {name!r} matched groups {hits}; expected exactly 1")
    return hits[0]


def resolve_groups(arm: str | None = None, groups: str | list[str] | tuple[str, ...] | None = None) -> list[str]:
    if groups is not None:
        if isinstance(groups, (list, tuple)):
            raw = [str(g).strip() for g in groups if str(g).strip()]
        elif str(groups).strip().lower() == "all":
            return list(ALL_GROUPS)
        elif str(groups).strip().lower() in ("", "none"):
            return []
        else:
            raw = [g.strip() for g in str(groups).split(",") if g.strip()]
        for g in raw:
            if g not in OLMICRO_GROUPS:
                raise ValueError(f"Unknown group {g!r}; expected subset of {ALL_GROUPS}")
        return raw
    if arm is not None:
        if arm not in ARM_GROUPS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {tuple(ARM_GROUPS)}")
        return list(ARM_GROUPS[arm])
    return list(ARM_GROUPS["r_sd500_blocks"])


def build_transfer_init(
    *,
    src: str | Path | None,
    out: str | Path,
    groups: list[str] | tuple[str, ...],
    seed: int = 0,
    size: str = "275m",
    config: OlmicroConfig | None = None,
    compare: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    arm: str | None = None,
) -> dict:
    register_olmicro()
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    src_str = "none" if src is None else str(src)

    if config is None:
        if src_str != "none" and (Path(src_str) / "config.json").exists():
            config = OlmicroConfig.from_pretrained(src_str)
        elif compare is not None and (Path(compare) / "config.json").exists():
            config = OlmicroConfig.from_pretrained(str(compare))
        else:
            config = build_olmicro_config(size)

    set_seed(seed)
    torch.manual_seed(seed)
    model = OlmicroForCausalLM(config).to(dtype=dtype)
    sd = model.state_dict()

    param_groups = {k: classify_olmicro_param(k) for k in sd}

    if compare is not None:
        ref_model = AutoModelForCausalLM.from_pretrained(str(compare), dtype=dtype)
        ref = ref_model.state_dict()
        diff = max((sd[k].float() - ref[k].float()).abs().max().item() for k in sd if k in ref)
        print(f"base init vs {compare}: max |diff| = {diff:.3g}", flush=True)
        if diff != 0.0:
            raise AssertionError(f"Base init differs from {compare} by max |diff| = {diff:.3g}")
        del ref_model, ref

    selected = set(groups)
    transferred_counts = {g: 0 for g in ALL_GROUPS}
    kept_counts = {g: 0 for g in ALL_GROUPS}

    if src_str != "none" and selected:
        src_model = AutoModelForCausalLM.from_pretrained(src_str, dtype=dtype)
        src_sd = src_model.state_dict()
        for k in sd:
            g = param_groups[k]
            if g in selected:
                sd[k].copy_(src_sd[k].to(dtype=sd[k].dtype))
                transferred_counts[g] += sd[k].numel()
            else:
                kept_counts[g] += sd[k].numel()
        del src_model, src_sd
    else:
        for k in sd:
            kept_counts[param_groups[k]] += sd[k].numel()

    model.load_state_dict(sd)
    model.save_pretrained(out_dir, safe_serialization=True)

    tok_src = tokenizer_path
    if tok_src is None:
        for cand in (src_str if src_str != "none" else None, compare):
            if cand and ((Path(cand) / "tokenizer.json").exists() or (Path(cand) / "tokenizer_config.json").exists()):
                tok_src = cand
                break
    if tok_src is not None:
        tok = AutoTokenizer.from_pretrained(str(tok_src))
        tok.save_pretrained(out_dir)

    meta = {
        "arm": arm,
        "src": src_str,
        "groups": list(groups),
        "seed": seed,
        "size": size,
        "dtype": str(dtype).replace("torch.", ""),
        "layer_types": list(config.layer_types),
        "total_params": sum(p.numel() for p in sd.values()),
        "transferred_params": sum(transferred_counts.values()),
        "kept_params": sum(kept_counts.values()),
        "transferred_per_group": transferred_counts,
        "kept_per_group": kept_counts,
    }
    (out_dir / "transfer.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("transferred params per group:", transferred_counts, flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARM_GROUPS), default=None, help="named Olmicro PPT arm")
    ap.add_argument("--src", default="none", help="Stage-1 HF checkpoint dir, or 'none' for c4_only")
    ap.add_argument("--groups", default=None, help="comma-separated groups or 'all' (overrides --arm)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", default="275m", help="Olmicro size (default: 275m)")
    ap.add_argument("--out", required=True, help="output HF checkpoint directory")
    ap.add_argument("--compare", default=None, help="optional c4_only/s<seed>/ckpt/step0 to assert zero base diff")
    ap.add_argument("--tokenizer", default=None, help="optional tokenizer name or path to save into --out")
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    args = ap.parse_args()

    groups = resolve_groups(arm=args.arm, groups=args.groups)
    if args.arm == "c4_only":
        src = "none"
    else:
        src = args.src
    build_transfer_init(
        src=src,
        out=args.out,
        groups=groups,
        seed=args.seed,
        size=args.size,
        compare=args.compare,
        tokenizer_path=args.tokenizer,
        dtype=getattr(torch, args.dtype),
        arm=args.arm,
    )


if __name__ == "__main__":
    main()
