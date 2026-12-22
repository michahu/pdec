from __future__ import annotations

import argparse
import json
import math
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from pdec.olmicro_hf import OlmicroConfig, OlmicroForCausalLM, build_olmicro_config, register_olmicro

CKPT_STEPS = {
    "formal": [0, 50, 100, 250, 500],
    "c4": [0, 50, 100, 200, 250, 350, 500, 650, 700, 1000, 1500, 2000, 3000, 5000, 8000, 10000],
    "c4_sparse": [0, 250, 500, 1000, 2000, 5000, 10000],
}

DEFAULTS: dict[str, Any] = dict(
    size="275m",
    stage="c4",
    ckpt_mode="dense",
    seed=0,
    data_seed=None,
    max_steps=10000,
    global_batch_size=32,
    micro_batch_size=4,
    seq_len=2048,
    lr=1.0e-3,
    min_lr_frac=0.1,
    warmup_steps=500,
    schedule="cosine",
    wsd_decay_frac=0.1,
    weight_decay=0.1,
    betas=[0.9, 0.95],
    adam_eps=1.0e-8,
    grad_clip=1.0,
    z_loss_multiplier=1.0e-5,
    dtype="bfloat16",
    grad_checkpointing=False,
    log_every=5,
    tokenizer="allenai/Olmo-3-1025-7B",
    tokenizer_revision="a81bae42db3975be1671e27b9c9a56da1a9f980f",
    attn_implementation="sdpa",
)


def _setup_distributed() -> tuple[int, int, int]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def lr_at(step: int, cfg: dict[str, Any]) -> float:
    max_steps = max(1, int(cfg["max_steps"]))
    warmup = min(int(cfg["warmup_steps"]), max_steps)
    peak = float(cfg["lr"])
    lo = float(cfg["min_lr_frac"])
    if warmup > 0 and step < warmup:
        return peak * (step + 1) / warmup
    if cfg["schedule"] == "wsd":
        decay_steps = max(1, int(round(max_steps * float(cfg.get("wsd_decay_frac", 0.1)))))
        decay_start = max(warmup, max_steps - decay_steps)
        if step < decay_start:
            return peak
        p = min(1.0, (step - decay_start) / max(1, max_steps - decay_start))
        return peak * (lo + (1.0 - lo) * (1.0 - p))
    p = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return peak * (lo + (1.0 - lo) * 0.5 * (1.0 + math.cos(math.pi * p)))


def resolve_ckpt_steps(stage: str, ckpt_mode: str, max_steps: int, custom_steps: list[int] | None = None) -> set[int]:
    if custom_steps is not None:
        return {s for s in custom_steps if 0 <= s <= max_steps} | {0, max_steps}
    key = stage if ckpt_mode == "dense" else f"{stage}_{ckpt_mode}"
    base = CKPT_STEPS.get(key, CKPT_STEPS.get(stage, [0, max_steps]))
    return {s for s in base if 0 <= s <= max_steps} | {0, max_steps}


class MemmapTokenDataset:

    def __init__(self, data_dir: str | Path, seq_len: int | None = None, seed: int = 0):
        self.data_dir = Path(data_dir)
        meta = json.loads((self.data_dir / "meta.json").read_text())
        self.n_seq = int(meta["n_seq"])
        self.file_seq_len = int(meta["seq_len"])
        self.seq_len = int(seq_len or self.file_seq_len)
        if self.seq_len > self.file_seq_len:
            raise ValueError(f"Requested seq_len={self.seq_len} > dataset seq_len={self.file_seq_len}")
        self.mm = np.memmap(
            self.data_dir / "tokens.bin",
            dtype=np.uint32,
            mode="r",
            shape=(self.n_seq, self.file_seq_len),
        )
        rng = np.random.default_rng(seed)
        self.order = rng.permutation(self.n_seq)

    def get_batch(self, start_seq_idx: int, batch_size: int) -> torch.Tensor:
        idxs = [int(self.order[(start_seq_idx + i) % self.n_seq]) for i in range(batch_size)]
        arr = np.asarray(self.mm[idxs, : self.seq_len], dtype=np.int64)
        return torch.from_numpy(arr)


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.AdamW:
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.dim() < 2 or "embed_tokens" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": float(cfg["weight_decay"])},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=float(cfg["lr"]),
        betas=(float(cfg["betas"][0]), float(cfg["betas"][1])),
        eps=float(cfg["adam_eps"]),
    )


def _save_hf_checkpoint(model, ckpt_dir: Path, tokenizer=None) -> None:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    raw = model.module if isinstance(model, DDP) else model
    raw.save_pretrained(ckpt_dir, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(ckpt_dir)


def _write_trainer_state(out: Path, log_history: list[dict], step: int, max_steps: int) -> None:
    state = {"global_step": step, "max_steps": max_steps, "log_history": log_history}
    (out / "trainer_state.json").write_text(json.dumps(state, indent=2) + "\n")


def train(
    cfg: dict[str, Any],
    *,
    data_dir: str | Path,
    out_dir: str | Path,
    init_from: str | Path = "none",
    model_config: OlmicroConfig | None = None,
    tokenizer=None,
    ckpt_steps: list[int] | None = None,
    device_override: str | None = None,
) -> dict[str, Any]:
    register_olmicro()
    rank, local_rank, world_size = _setup_distributed()
    is_main = rank == 0

    out = Path(out_dir)
    if is_main:
        out.mkdir(parents=True, exist_ok=True)
        (out / "train_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    if device_override:
        dev = torch.device(device_override)
    elif torch.cuda.is_available():
        dev = torch.device(f"cuda:{local_rank}")
    else:
        dev = torch.device("cpu")

    use_bf16 = dev.type == "cuda" and cfg["dtype"] == "bfloat16"
    model_dtype = torch.bfloat16 if use_bf16 else torch.float32
    seed = int(cfg["seed"])
    data_seed = seed if cfg["data_seed"] is None else int(cfg["data_seed"])

    if tokenizer is None:
        init_p = Path(str(init_from)) if str(init_from) != "none" else None
        if init_p and ((init_p / "tokenizer.json").exists() or (init_p / "tokenizer_config.json").exists()):
            tokenizer = AutoTokenizer.from_pretrained(init_p)
        elif cfg.get("tokenizer"):
            tok_kw = {}
            if cfg.get("tokenizer_revision") and not Path(str(cfg["tokenizer"])).exists():
                tok_kw["revision"] = cfg["tokenizer_revision"]
            tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer"], **tok_kw)

    if str(init_from) == "none":
        mcfg = model_config or build_olmicro_config(cfg["size"])
        mcfg._attn_implementation = cfg.get("attn_implementation", "sdpa") if dev.type == "cuda" else "eager"
        set_seed(seed)
        torch.manual_seed(seed)
        model = OlmicroForCausalLM(mcfg).to(dtype=model_dtype)
    else:
        attn_impl = cfg.get("attn_implementation", "sdpa") if dev.type == "cuda" else "eager"
        model = AutoModelForCausalLM.from_pretrained(str(init_from), dtype=model_dtype, attn_implementation=attn_impl)

    if cfg.get("grad_checkpointing", False):
        model.gradient_checkpointing_enable()

    model = model.to(dev)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if dev.type == "cuda" else None)

    global_bs = int(cfg["global_batch_size"])
    micro_bs = int(cfg["micro_batch_size"])
    if global_bs % (micro_bs * world_size) != 0:
        raise ValueError(
            f"global_batch_size={global_bs} must be divisible by micro_batch_size*world_size={micro_bs * world_size}"
        )
    grad_accum = global_bs // (micro_bs * world_size)
    max_steps = int(cfg["max_steps"])
    log_every = max(1, int(cfg["log_every"]))
    z_loss_mult = float(cfg.get("z_loss_multiplier", 0.0))

    dataset = MemmapTokenDataset(data_dir, seq_len=int(cfg["seq_len"]), seed=data_seed)
    opt = build_optimizer(model, cfg)
    save_steps = resolve_ckpt_steps(cfg["stage"], cfg.get("ckpt_mode", "dense"), max_steps, ckpt_steps)

    if 0 in save_steps and is_main:
        _save_hf_checkpoint(model, out / "ckpt" / "step0", tokenizer)
        print("Saved checkpoint step0", flush=True)

    log_history: list[dict[str, Any]] = []
    log_fh = open(out / "train_log.jsonl", "w") if is_main else None
    t0 = time.time()
    model.train()

    try:
        for step in range(1, max_steps + 1):
            cur_lr = lr_at(step - 1, cfg)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            base_seq = (step - 1) * global_bs

            for micro in range(grad_accum):
                seq_offset = base_seq + (micro * world_size + rank) * micro_bs
                ids = dataset.get_batch(seq_offset, micro_bs).to(dev, non_blocking=True)
                sync_ctx = (
                    model.no_sync() if (world_size > 1 and micro < grad_accum - 1) else nullcontext()
                )
                amp_ctx = (
                    torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
                )
                with sync_ctx, amp_ctx:
                    logits = model(ids, use_cache=False).logits
                    vocab_size = logits.size(-1)
                    flat_bf16 = logits[:, :-1, :].reshape(-1, vocab_size)
                    del logits
                    shift_logits = flat_bf16.float()
                    del flat_bf16
                    shift_labels = ids[:, 1:].reshape(-1)
                    ce = F.cross_entropy(shift_logits, shift_labels)
                    loss = ce
                    if z_loss_mult > 0.0:
                        lse = torch.logsumexp(shift_logits, dim=-1)
                        loss = loss + z_loss_mult * lse.pow(2).mean()
                    del shift_logits
                    (loss / grad_accum).backward()
                    step_loss += ce.detach().item() / grad_accum

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["grad_clip"])).item()
            opt.step()

            if world_size > 1:
                t_loss = torch.tensor(step_loss, device=dev)
                dist.all_reduce(t_loss, op=dist.ReduceOp.AVG)
                step_loss = t_loss.item()

            if is_main and (step % log_every == 0 or step == 1 or step == max_steps or step in save_steps):
                rec = {
                    "step": step,
                    "loss": round(step_loss, 6),
                    "learning_rate": cur_lr,
                    "grad_norm": round(float(grad_norm), 4),
                    "tokens": step * global_bs * int(cfg["seq_len"]),
                    "elapsed_s": round(time.time() - t0, 2),
                }
                log_history.append(rec)
                log_fh.write(json.dumps(rec) + "\n")
                log_fh.flush()
                if step == 1 or step % max(log_every * 10, 50) == 0 or step in save_steps:
                    print(
                        f"step {step:5d}/{max_steps} | loss {step_loss:.4f} | lr {cur_lr:.2e} "
                        f"| gnorm {grad_norm:.2f} | {rec['elapsed_s']:.1f}s",
                        flush=True,
                    )

            if step in save_steps and is_main:
                _save_hf_checkpoint(model, out / "ckpt" / f"step{step}", tokenizer)
                _write_trainer_state(out, log_history, step, max_steps)
                print(f"Saved checkpoint step{step}", flush=True)
    finally:
        if log_fh is not None:
            log_fh.close()

    if is_main:
        _write_trainer_state(out, log_history, max_steps, max_steps)

    summary = {
        "out": str(out),
        "stage": cfg["stage"],
        "seed": seed,
        "max_steps": max_steps,
        "final_loss": log_history[-1]["loss"] if log_history else None,
        "saved_steps": sorted(save_steps),
    }
    if is_main:
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def load_config(config_path: str | None, overrides: dict[str, Any]) -> dict[str, Any]:
    cfg = dict(DEFAULTS)
    if config_path:
        loaded = yaml.safe_load(Path(config_path).read_text()) or {}
        stage_ov = loaded.pop("stages", {})
        cfg.update(loaded)
        stage = overrides.get("stage") or cfg["stage"]
        if stage in stage_ov:
            cfg.update(stage_ov[stage])
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="YAML config (e.g. configs/olmicro_ppt/olmicro_275m.yaml)")
    ap.add_argument("--stage", choices=["formal", "c4"], default=None)
    ap.add_argument("--ckpt-mode", choices=["dense", "sparse"], default=None)
    ap.add_argument("--init-from", default="none", help="HF checkpoint dir, or 'none' for random init")
    ap.add_argument("--data-dir", required=True, help="directory with tokens.bin + meta.json")
    ap.add_argument("--out", required=True, help="output run directory")
    ap.add_argument("--size", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data-seed", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--global-batch-size", type=int, default=None)
    ap.add_argument("--micro-batch-size", type=int, default=None)
    ap.add_argument("--seq-len", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--warmup-steps", type=int, default=None)
    ap.add_argument("--schedule", choices=["cosine", "wsd"], default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dtype", choices=["bfloat16", "float32"], default=None)
    ap.add_argument("--grad-checkpointing", action="store_true", default=None)
    ap.add_argument("--log-every", type=int, default=None)
    ap.add_argument("--tokenizer", default=None)
    ap.add_argument("--tokenizer-revision", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    overrides = {
        k: v
        for k, v in vars(args).items()
        if k not in ("config", "init_from", "data_dir", "out", "device") and v is not None
    }
    cfg = load_config(args.config, overrides)
    train(cfg, data_dir=args.data_dir, out_dir=args.out, init_from=args.init_from, device_override=args.device)


if __name__ == "__main__":
    main()
