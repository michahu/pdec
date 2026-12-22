from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .forward import GraphModel
from .graph import full_config_stage1
from .model_utils import Dims, layer_types, load_model
from .prune import evaluate, load_cfg
from .tasks import make_task
from .transitions import init_stage1_


@torch.no_grad()
def induction_head_scores(model, task, n_batches=8, bz=16):
    dims = Dims.of(model)
    keys = ["prev", "dup", "induction", "bos"]
    acc = {k: torch.zeros(dims.L, dims.H) for k in keys}
    count = 0
    lo, hi = task.n_range
    o = len(getattr(task, "prefix", [0]))
    try:
        for _ in range(n_batches):
            n = (lo + hi) // 2
            task.n_range = (n, n)
            input_ids, *_ = task.batch(bz, model.device)
            att = torch.stack(model(input_ids, output_attentions=True).attentions).cpu()
            for i in range(0, n - 1):
                q = o + n + i
                acc["prev"] += att[:, :, :, q, q - 1].mean(1)
                acc["dup"] += att[:, :, :, q, o + i].mean(1)
                acc["induction"] += att[:, :, :, q, o + i + 1].mean(1)
                acc["bos"] += att[:, :, :, q, 0].mean(1)
                count += 1
    finally:
        task.n_range = (lo, hi)
    return {k: (v / max(count, 1)) for k, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="pruning config to take model / task / objective from")
    ap.add_argument("--set", action="append", help="override, e.g. --set task=sva_rc")
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--task")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--groups", type=int, nargs="+", default=[1, 2], help="position_groups values to test")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cfg = load_cfg(args.config, args.set)
    for k in ("model", "revision", "task"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)

    model, tok = load_model(cfg["model"], cfg["revision"], args.device, getattr(torch, cfg.get("dtype", "float32")))
    dims = Dims.of(model)
    task = make_task(cfg["task"], tok, seed=0, objective=cfg["objective"], **cfg["task_kwargs"])
    report = {"model": cfg["model"], "revision": cfg["revision"], "task": cfg["task"], "objective": task.objective,
              "layer_types": layer_types(model)}

    gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
    gm = GraphModel(model, gcfg, 1, ln_mode="real", G=2)
    gp = gm.make_params()
    init_stage1_(gm, gp, task)
    input_ids, *_ = task.batch(8, model.device)
    with torch.no_grad():
        diff = (gm(input_ids, gm.all_on(8, model.device), gp) - model(input_ids).logits).abs().max().item()
    report["real_ln_max_logit_diff"] = diff
    report["real_ln"] = evaluate(gm, gp, lambda b: gm.all_on(b, model.device), task, 10, 32)

    for G in args.groups:
        gm = GraphModel(model, gcfg, 1, ln_mode="linear", G=G)
        gp = gm.make_params()
        init_stage1_(gm, gp, task)
        report[f"linear_ln_G{G}"] = evaluate(gm, gp, lambda b: gm.all_on(b, model.device), task, 10, 32)

    if cfg["task"] == "induction":
        sc = induction_head_scores(model, task)
        report["head_scores"] = {k: v.tolist() for k, v in sc.items()}
        report["top_heads"] = {
            k: [(f"L{int(i) // dims.H}H{int(i) % dims.H}", round(float(v), 3))
                for v, i in zip(*sc[k].flatten().topk(6))] for k in sc}

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "head_scores"}, indent=1))


if __name__ == "__main__":
    main()
