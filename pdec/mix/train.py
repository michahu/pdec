from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from ..prune import _numbers, set_seed
from .policies import make_policy
from .skills import make_family

DEFAULTS = dict(
    task="lego", task_kwargs={},
    policy="uniform", policy_kwargs={},
    seed=0, data_seed=None, device="cuda",
    n_layer=4, n_head=4, d_model=128, d_mlp=512, rotary_pct=0.25,
    steps=20000, batch_size=128, lr=1e-3, warmup=500, schedule="cosine", min_lr_frac=0.1,
    weight_decay=0.1, betas=[0.9, 0.98], grad_clip=1.0,
    loss_on="answer",
    eval_every=100, n_eval=512, eval_batch_size=512,
    ckpt_steps="log", n_ckpt=40,
    acc_thresholds=[0.5, 0.9, 0.99],
)


def load_cfg(path, overrides):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    for o in overrides or []:
        k, v = o.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return {k: _numbers(v) for k, v in cfg.items()}


def build_model(cfg, vocab_size, max_len):
    mc = GPTNeoXConfig(
        vocab_size=vocab_size, hidden_size=cfg["d_model"], num_hidden_layers=cfg["n_layer"],
        num_attention_heads=cfg["n_head"], intermediate_size=cfg["d_mlp"], rotary_pct=cfg["rotary_pct"],
        max_position_embeddings=max(64, 2 ** math.ceil(math.log2(max_len))), use_parallel_residual=True,
        hidden_dropout=0.0, attention_dropout=0.0, tie_word_embeddings=False, bos_token_id=0, eos_token_id=0)
    return GPTNeoXForCausalLM(mc)


def lr_at(step, cfg):
    if step < cfg["warmup"]:
        return cfg["lr"] * (step + 1) / cfg["warmup"]
    if cfg["schedule"] == "constant":
        return cfg["lr"]
    p = (step - cfg["warmup"]) / max(1, cfg["steps"] - cfg["warmup"])
    lo = cfg["min_lr_frac"]
    return cfg["lr"] * (lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(p, 1.0))))


def ckpt_schedule(cfg):
    if cfg["ckpt_steps"] == "log":
        steps = np.unique(np.round(np.geomspace(10, cfg["steps"], cfg["n_ckpt"])).astype(int))
        return sorted(set([0] + steps.tolist() + [cfg["steps"]]))
    return sorted(set(cfg["ckpt_steps"]) | {cfg["steps"]})


def per_example_loss(logits, ids, mask):
    ce = F.cross_entropy(logits[:, :-1].float().transpose(1, 2), ids[:, 1:], reduction="none")
    m = mask[:, 1:].float()
    n = m.sum(1)
    return (ce * m).sum(1) / n.clamp(min=1), n, ce, m


@torch.no_grad()
def evaluate(model, eval_sets, bz):
    model.eval()
    out = {}
    for name, (ids, mask) in eval_sets.items():
        tot_loss = tot_tok = tot_acc_tok = tot_acc_seq = 0.0
        for i in range(0, ids.size(0), bz):
            x, m = ids[i:i + bz], mask[i:i + bz]
            logits = model(x).logits
            loss, n, ce, mf = per_example_loss(logits, x, m)
            correct = (logits[:, :-1].argmax(-1) == x[:, 1:]).float()
            tot_loss += (ce * mf).sum().item()
            tot_tok += mf.sum().item()
            tot_acc_tok += (correct * mf).sum().item()
            tot_acc_seq += ((correct * mf).sum(1) == mf.sum(1)).float().sum().item()
        out[name] = {"loss": tot_loss / tot_tok, "acc_tok": tot_acc_tok / tot_tok, "acc": tot_acc_seq / ids.size(0)}
    model.train()
    return out


def run(cfg, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(cfg, indent=2))
    set_seed(cfg["seed"])
    dev = torch.device(cfg["device"] if cfg["device"] != "cuda" or torch.cuda.is_available() else "cpu")
    data_seed = cfg["seed"] if cfg["data_seed"] is None else cfg["data_seed"]
    family = make_family(cfg["task"], **cfg["task_kwargs"])
    K = len(family.skills)
    tok = family.tokenizer()
    rng = np.random.default_rng(data_seed)
    eval_rng = np.random.default_rng(10_000 + data_seed)
    eval_sets = {}
    for k, name in enumerate(family.skills):
        ids, mask = family.sample(k, cfg["n_eval"], eval_rng)
        eval_sets[name] = (torch.as_tensor(ids, device=dev), torch.as_tensor(mask, device=dev))

    model = build_model(cfg, len(family.vocab), family.max_len).to(dev)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=cfg["lr"], betas=tuple(cfg["betas"]))
    policy = make_policy(cfg["policy"], family, **cfg["policy_kwargs"])
    ckpts = set(ckpt_schedule(cfg))

    def save_ckpt(step):
        d = out / "ckpt" / f"step{step}"
        model.save_pretrained(d, safe_serialization=True)
        tok.save_pretrained(d)

    log = {k: [] for k in ("weights", "counts", "loss", "ntok")}

    def save_log():
        np.savez_compressed(out / "train.npz", skills=np.array(family.skills),
                            **{k: np.array(v) for k, v in log.items()})
    t0 = time.time()
    model.train()
    with open(out / "eval.jsonl", "w") as evf:
        for step in range(cfg["steps"] + 1):
            if step in ckpts:
                save_ckpt(step)
                if log["weights"]:
                    save_log()
            if step % cfg["eval_every"] == 0 or step == cfg["steps"]:
                ev = evaluate(model, eval_sets, cfg["eval_batch_size"])
                policy.observe_eval(step, np.array([ev[n]["loss"] for n in family.skills]))
                rec = {"step": step, "time": round(time.time() - t0, 1), "eval": ev, "policy": policy.state()}
                evf.write(json.dumps(rec) + "\n")
                evf.flush()
                if step % (cfg["eval_every"] * 10) == 0:
                    accs = " ".join(f"{n}:{v['acc']:.2f}" for n, v in ev.items())
                    w = " ".join(f"{x:.2f}" for x in policy.weights())
                    print(f"step {step} ({time.time() - t0:.0f}s) acc {accs} | w {w}", flush=True)
            if step == cfg["steps"]:
                break

            w = policy.weights()
            counts = rng.multinomial(cfg["batch_size"], w)
            parts = [family.sample(k, int(c), rng) for k, c in enumerate(counts) if c > 0]
            T = max(p[0].shape[1] for p in parts)
            ids = np.concatenate([np.pad(p[0], ((0, 0), (0, T - p[0].shape[1])), constant_values=family.pad_id)
                                  for p in parts])
            mask = np.concatenate([np.pad(p[1], ((0, 0), (0, T - p[1].shape[1]))) for p in parts])
            dom = np.concatenate([np.full(int(c), k) for k, c in enumerate(counts) if c > 0])
            ids, mask = torch.as_tensor(ids, device=dev), torch.as_tensor(mask, device=dev)

            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            logits = model(ids).logits
            ex_loss, ntok, *_ = per_example_loss(logits, ids, mask)
            if cfg["loss_on"] == "all":
                valid = ids != family.pad_id
                valid[:, 0] = False
                loss = per_example_loss(logits, ids, valid)[0].mean()
            else:
                loss = ex_loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()

            el, nt = ex_loss.detach().cpu().numpy(), ntok.cpu().numpy()
            dl = np.full(K, np.nan)
            dn = np.zeros(K)
            for k in range(K):
                sel = dom == k
                if sel.any():
                    dn[k] = nt[sel].sum()
                    dl[k] = (el[sel] * nt[sel]).sum() / dn[k]
            policy.update(step, dl, counts)
            log["weights"].append(w)
            log["counts"].append(counts)
            log["loss"].append(dl)
            log["ntok"].append(dn)
    save_log()
    from .complexity import summarize_run
    summary = summarize_run(out)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["final"], indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", help="override, e.g. --set policy=ado")
    args = ap.parse_args()
    run(load_cfg(args.config, args.set), args.out)


if __name__ == "__main__":
    main()
