from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .forward import GraphModel, GraphParams
from .graph import (PARTS, EdgeSampler, cleanup_stage3, config_from_json, config_to_json, count_edges,
                    count_stage2_edges, full_config_stage1, to_stage2, to_stage3)
from .model_utils import Dims, load_model
from .tasks import make_task
from .transitions import init_stage1_, init_stage2_, init_stage3_

DEFAULTS = dict(
    model="EleutherAI/pythia-160m", revision=None, device="cuda", dtype="float32",
    task="induction", task_kwargs={}, objective=None, seed=0,
    ln_mode="linear", position_groups=2,
    stages=[1, 2, 3], input_run=None,
    coef=[1e-4, 1e-4, 1e-4], max_steps=[4000, 3000, 3000], min_steps_after_converged=[500, 500, 500],
    pretrain_steps=[0, 0, 0],
    batch_size=32, n_repeat=4, init_sample_param=10.0,
    lr_sampler=0.1, lr_oa=0.002, lr_out_oa=1e-4, lr_ln_var=0.1,
    eval_batches=50, eval_batch_size=32, log_every=50,
    max_stage2_edges=40000,
    coef_warmup_steps=0,
    clip_constants=None,
    head_head_mult=1.0,
    head_head_acts="qkv",
    checkpoint_layers=False,
)


def _numbers(v):
    if isinstance(v, list):
        return [_numbers(x) for x in v]
    if isinstance(v, dict):
        return {k: _numbers(x) for k, x in v.items()}
    if isinstance(v, str):
        try:
            return float(v) if any(c in v for c in ".eE") else v
        except ValueError:
            return v
    return v


def is_head_head(key, acts="qkv"):
    return len(key) == 4 and key[1] in tuple(acts) and str(key[3]).startswith("attn_output-")


def load_cfg(path, overrides):
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    for o in overrides or []:
        k, v = o.split("=", 1)
        cfg[k] = yaml.safe_load(v)
    return {k: _numbers(v) for k, v in cfg.items()}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class Logger:
    def __init__(self, path):
        self.f = open(path, "a")

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        print(msg, flush=True)
        print(msg, file=self.f, flush=True)

    def close(self):
        if not self.f.closed:
            self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def kl_on_labelled(logits, target_logits, labels):
    sel = labels[:, 1:] != -100
    lp = F.log_softmax(logits[:, :-1][sel].float(), -1)
    lq = F.log_softmax(target_logits[:, :-1][sel].float(), -1)
    return F.kl_div(lp, lq, log_target=True, reduction="batchmean")


def pair_logits(logits, labels, alts):
    sel = labels[:, 1:] != -100
    idx = torch.stack([labels[:, 1:][sel], alts[:, 1:][sel]], -1)
    return logits[:, :-1][sel].float().gather(-1, idx)


def pair_kl(logits, target_logits, labels, alts):
    lp = F.log_softmax(pair_logits(logits, labels, alts), -1)
    lq = F.log_softmax(pair_logits(target_logits, labels, alts), -1)
    return F.kl_div(lp, lq, log_target=True, reduction="batchmean")


def task_loss(objective, logits, target_logits, labels, alts=None):
    if objective == "pair_kl":
        return pair_kl(logits, target_logits, labels, alts)
    assert objective == "kl", objective
    return kl_on_labelled(logits, target_logits, labels)


@torch.no_grad()
def evaluate(gm: GraphModel, gp: GraphParams, masks_fn, task, n_batches, bz, attn_override=None, mlp_override=None):
    model, dev = gm.model, gm.model.device
    s = defaultdict(float)
    for _ in range(n_batches):
        input_ids, labels, _, alts = task.batch(bz, dev)
        target = model(input_ids).logits
        logits = gm(input_ids, masks_fn(input_ids.size(0)), gp, attn_override=attn_override,
                    mlp_override=mlp_override)
        sel = labels[:, 1:] != -100
        p, tp, y = logits[:, :-1].argmax(-1), target[:, :-1].argmax(-1), labels[:, 1:]
        s["kl_div"] += kl_on_labelled(logits, target, labels).item()
        if alts is not None:
            ld, tld = (lambda x: x[:, 0] - x[:, 1])(pair_logits(logits, labels, alts)), \
                (lambda x: x[:, 0] - x[:, 1])(pair_logits(target, labels, alts))
            s["pair_kl"] += pair_kl(logits, target, labels, alts).item()
            s["pair_match"] += ((ld > 0) == (tld > 0)).float().mean().item()
            s["pair_acc"] += (ld > 0).float().mean().item()
            s["orig_pair_acc"] += (tld > 0).float().mean().item()
            s["logit_diff"] += ld.mean().item()
            s["orig_logit_diff"] += tld.mean().item()
        s["acc_match_tok"] += (p == tp)[sel].float().mean().item()
        s["acc_task_tok"] += (p == y)[sel].float().mean().item()
        s["orig_acc_task_tok"] += (tp == y)[sel].float().mean().item()
        if task.seq_level:
            s["acc_match_seq"] += ((p == tp) | ~sel).all(1).float().mean().item()
            s["acc_task_seq"] += ((p == y) | ~sel).all(1).float().mean().item()
    out = {k: v / n_batches for k, v in s.items()}
    if "logit_diff" in out:
        out["logit_diff_recovered"] = out["logit_diff"] / out["orig_logit_diff"] if out["orig_logit_diff"] else 0.0
    return out


def param_groups(gp: GraphParams, stage, cfg, pretrain=False):
    if pretrain:
        groups = [{"params": [gp.out_oa], "lr": cfg["lr_oa"]}]
        if stage >= 2:
            groups.append({"params": [gp.vb], "lr": cfg["lr_oa"]})
        if stage == 3:
            groups.append({"params": [gp.qb, gp.kb], "lr": cfg["lr_oa"]})
        return groups
    groups = [{"params": [gp.out_oa], "lr": cfg["lr_out_oa"]}]
    if stage >= 2 or cfg["ln_mode"] == "linear":
        groups.append({"params": [gp.log_var], "lr": cfg["lr_ln_var"]})
    if stage < 3:
        groups.append({"params": [gp.in_oa], "lr": cfg["lr_oa"]})
    if stage >= 2:
        groups.append({"params": [gp.vb], "lr": cfg["lr_oa"]})
    if stage == 3:
        groups.append({"params": [gp.qb, gp.kb], "lr": cfg["lr_oa"]})
    return groups


def train_stage(gm, gp, sampler, task, cfg, s, log):
    model, dev = gm.model, gm.model.device
    i = s - 1
    coef = cfg["coef"][i]

    if cfg["pretrain_steps"][i] > 0:
        opt = torch.optim.AdamW(param_groups(gp, s, cfg, pretrain=True), weight_decay=0)
        for step in range(cfg["pretrain_steps"][i]):
            input_ids, labels, _, alts = task.batch(cfg["batch_size"], dev)
            with torch.no_grad():
                target = model(input_ids).logits
            loss = task_loss(task.objective, gm(input_ids, sampler.sample_binary_masks(input_ids.size(0)), gp),
                             target, labels, alts)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if (step + 1) % cfg["log_every"] == 0:
                log(f"  pretrain {step + 1}: kl {loss.item():.5f}")

    sampler_opt = torch.optim.AdamW(sampler.parameters(), lr=cfg["lr_sampler"], weight_decay=0, betas=(0.9, 0.995))
    oa_opt = torch.optim.AdamW(param_groups(gp, s, cfg), weight_decay=0)
    bz, rep = cfg["batch_size"], cfg["n_repeat"]
    assert bz % rep == 0
    count_down = cfg["min_steps_after_converged"][i]
    seen_pruning = False
    logs = defaultdict(list)
    t0 = time.time()
    steps_done = 0
    for step in range(cfg["max_steps"][i]):
        steps_done = step + 1
        input_ids, labels, _, alts = task.batch(bz // rep, dev)
        input_ids, labels = input_ids.repeat(rep, 1), labels.repeat(rep, 1)
        alts = None if alts is None else alts.repeat(rep, 1)
        with torch.no_grad():
            target = model(input_ids).logits
        masks = sampler.sample_masks(bz)
        kl = task_loss(task.objective, gm(input_ids, masks, gp), target, labels, alts)
        penalty = sampler.penalty()
        ramp = min(1.0, (step + 1) / cfg["coef_warmup_steps"]) if cfg["coef_warmup_steps"] else 1.0
        loss = kl + ramp * coef * penalty
        sampler_opt.zero_grad()
        oa_opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(sampler.parameters(), 5)
        if cfg["clip_constants"]:
            torch.nn.utils.clip_grad_norm_([q for g in oa_opt.param_groups for q in g["params"]], cfg["clip_constants"])
        sampler_opt.step()
        oa_opt.step()
        logs["kl_div"].append(kl.item())
        logs["expected_edges"].append(penalty.item())

        p = sampler.sample_params.detach()
        undecided = int(((p > -1) & (p < 1)).sum().item())
        if not seen_pruning and p.numel() and bool((p < 1).any()):
            seen_pruning = True
        if (step + 1) % cfg["log_every"] == 0:
            log(f"  step {step + 1} ({time.time() - t0:.0f}s) kl {np.mean(logs['kl_div']):.5f} "
                f"E[edges] {np.mean(logs['expected_edges']):.1f} on {(p > 0).sum().item()} undecided {undecided}")
            logs = defaultdict(list)
            if p.numel() and p.max().item() < -2:
                log("  all edges pruned, stopping")
                break
        if undecided > 0 or step + 1 < cfg["coef_warmup_steps"] or not seen_pruning:
            count_down = cfg["min_steps_after_converged"][i]
        else:
            count_down -= 1
            if count_down <= 0:
                break
    return steps_done


def load_stage(run_dir, s, model, cfg):
    meta = json.loads((Path(run_dir) / f"stage{s}.json").read_text())
    gp, obj = GraphParams.load(Path(run_dir) / f"stage{s}.pt", device=model.device)
    gm = GraphModel(model, config_from_json(meta["config_full"]), s,
                    ln_mode=meta.get("ln_mode", cfg["ln_mode"]), G=gp.G)
    return gm, gp, obj["mask"].to(model.device), config_from_json(meta["config_pruned"]), meta


def run(cfg, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(cfg, indent=2))
    with Logger(out / "logs.txt") as log:
        log(cfg)
        set_seed(cfg["seed"])
        model, tok = load_model(cfg["model"], cfg["revision"], cfg["device"], getattr(torch, cfg["dtype"]))
        dims = Dims.of(model)
        task = make_task(cfg["task"], tok, seed=cfg["seed"], objective=cfg["objective"], **cfg["task_kwargs"])
        eval_task = make_task(cfg["task"], tok, seed=cfg["seed"] + 12345, heldout=True, objective=cfg["objective"],
                              **cfg["task_kwargs"])
        raw_task = (make_task(cfg["task"], tok, seed=cfg["seed"] + 999, heldout=True, objective=cfg["objective"],
                              **{**cfg["task_kwargs"], "n_context": [0, 0]})
                    if max(cfg["task_kwargs"].get("n_context", [0, 0])) > 0 else None)
        log(f"task: {task.describe()}  objective: {task.objective}")
        G, dev = cfg["position_groups"], model.device

        summary = json.loads((out / "output.json").read_text()) if (out / "output.json").exists() else {}
        for s in cfg["stages"]:
            set_seed(cfg["seed"] + s)
            log(f"\n===== stage {s} =====")
            if s == 1:
                gcfg1 = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate,
                                           layer_types=dims.layer_types)
                gm = GraphModel(model, gcfg1, 1, cfg["ln_mode"], G)
                gp = gm.make_params()
                init_stage1_(gm, gp, task)
                gm.checkpoint_layers = cfg["checkpoint_layers"]
            else:
                if (out / f"stage{s - 1}.json").exists():
                    src_dir = out
                elif cfg["input_run"]:
                    src_dir = Path(cfg["input_run"])
                else:
                    raise ValueError(f"stage {s} requires stage{s - 1}.json in {out} or a non-empty --set input_run=...")
                gm_prev, gp_prev, mask_prev, pruned_prev, _ = load_stage(src_dir, s - 1, model, cfg)
                if s == 2:
                    n2 = count_stage2_edges(pruned_prev, dims.L, dims.H)
                    if n2 > cfg["max_stage2_edges"]:
                        log(f"stage-1 graph too dense: {n2} stage-2 edges > max_stage2_edges={cfg['max_stage2_edges']}. "
                            f"Use a higher stage-1 coef. Stopping.")
                        summary["stopped"] = {"stage": 2, "stage2_edges": n2}
                        (out / "output.json").write_text(json.dumps(summary, indent=2))
                        break
                    cfg2 = to_stage2(pruned_prev, dims.L, dims.H)
                    gm = GraphModel(model, cfg2, 2, "linear", G)
                    gp = gm.make_params()
                    init_stage2_(gm, gp, gm_prev, gp_prev, mask_prev, task)
                else:
                    parts = ("pass",) if dims.rot == 0 else (("rot",) if dims.rot == dims.hd else PARTS)
                    gm = GraphModel(model, to_stage3(pruned_prev, dims.L, dims.H, parts=parts), 3, "linear", G)
                    gp = gm.make_params()
                    init_stage3_(gm, gp, gm_prev, gp_prev, mask_prev)
            log(f"edges to prune: {gm.n_params}")
            weights = None
            if s == 1 and cfg["head_head_mult"] != 1.0:
                weights = torch.tensor([cfg["head_head_mult"] if is_head_head(k, cfg["head_head_acts"]) else 1.0
                                        for k in gm.param_keys])
                log(f"head->head edges ({cfg['head_head_acts']}): {int((weights != 1).sum())} of {gm.n_params}, "
                    f"cost x{cfg['head_head_mult']}")
            sampler = EdgeSampler(gm.n_params, gm.graph, cfg["init_sample_param"], weights=weights).to(dev)

            start = evaluate(gm, gp, lambda b: gm.all_on(b, dev), eval_task, 10, cfg["eval_batch_size"])
            log("full graph at stage start:", {k: round(v, 4) for k, v in start.items()})

            steps = train_stage(gm, gp, sampler, task, cfg, s, log) if gm.n_params else 0
            result = evaluate(gm, gp, sampler.sample_binary_masks, eval_task, cfg["eval_batches"], cfg["eval_batch_size"])
            if raw_task is not None:
                raw = evaluate(gm, gp, sampler.sample_binary_masks, raw_task, cfg["eval_batches"], cfg["eval_batch_size"])
                result.update({f"raw_{k}": v for k, v in raw.items() if k in ("pair_match", "logit_diff_recovered", "pair_kl")})
            mask = sampler.sample_binary_masks(1)[0].detach()
            pruned = gm.pruned_config(mask)
            if s == 3:
                pruned = cleanup_stage3(pruned, dims.H, logger=log)
            result.update(num_edges=int(mask.sum().item()), num_params=gm.n_params, steps=steps, coef=cfg["coef"][s - 1],
                          edges_after_cleanup=count_edges(pruned, s))
            if s == 1:
                result.update(head_head_edges=sum(int(m) for k, m in zip(gm.param_keys, mask.tolist()) if is_head_head(k)),
                              stage2_edges_if_expanded=count_stage2_edges(pruned, dims.L, dims.H))
            log(f"stage {s} result:", {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})

            meta = {"stage": s, "ln_mode": gm.ln_mode, "metrics": result, "metrics_full_graph": start,
                    "config_full": config_to_json(gm.config), "config_pruned": config_to_json(pruned)}
            (out / f"stage{s}.json").write_text(json.dumps(meta, indent=1))
            gp.save(out / f"stage{s}.pt", sample_params=sampler.sample_params.detach().cpu(), mask=mask.cpu())
            summary[f"stage{s}"] = result
            (out / "output.json").write_text(json.dumps(summary, indent=2))
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", action="append", help="override, e.g. --set coef=[1e-4,3e-4,3e-4]")
    args = ap.parse_args()
    run(load_cfg(args.config, args.set), args.out)


if __name__ == "__main__":
    main()
