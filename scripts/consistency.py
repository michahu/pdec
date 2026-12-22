import argparse
import json
from pathlib import Path

import torch

from pdec.graph import config_from_json, layer_keys
from pdec.harness import _BatchTask, last_stage, load_graph, load_module, score_semantics
from pdec.model_utils import layer_types, load_model
from pdec.prune import evaluate
from pdec.tasks import make_task

BAR = 0.02


@torch.no_grad()
def knockout(gm, gp, masks_fn, task, heads, n_batches, bz):
    dev = gm.model.device
    batches = [task.batch(bz, dev) for _ in range(n_batches)]

    def run(hs):
        tot = {}
        for b in batches:
            T = b[0].size(1)
            ko = torch.zeros(b[0].size(0), T, T, device=dev)
            ko[:, :, 0] = 1.0
            r = evaluate(gm, gp, masks_fn, _BatchTask(b, task.seq_level), 1, b[0].size(0),
                         attn_override={hd: ko for hd in hs})
            for k in ("pair_match", "logit_diff_recovered"):
                tot[k] = tot.get(k, 0.0) + r[k] / len(batches)
        return tot
    out = {f"L{l}H{h}": run([(l, h)]) for l, h in heads}
    out["all"] = run(heads)
    return out


def graph_heads(run):
    meta = json.loads((Path(run) / f"stage{last_stage(run)}.json").read_text())
    cfg = config_from_json(meta["config_pruned"])
    return {f"L{l}H{h}" for l in layer_keys(cfg) for h, v in cfg[l]["v"].items() if v}


def verdicts(res, tasks, in_graph):
    heads = list(next(iter(next(iter(res.values())).values()))["semantics"]["selectors"])
    rows = {}
    for hd in heads:
        row = {}
        for g, per_task in res.items():
            items = {}
            for t in tasks:
                sem = per_task[t]["semantics"]
                s = sem["selectors"][hd]
                c = next(k for k in s["weights"] if k != "to_bos")
                base = sem["graph_without_surrogates"]
                ko = per_task[t]["knockout"][hd]
                items[t] = {"concept": c, "w_graph": s["weights"][c], "w_model": s["model_weights"][c],
                            "iou_graph": round(s["attn_iou"], 3), "iou_model": round(s["model_attn_iou"], 3),
                            "cost": round(base["pair_match"] - s["replaced_alone"]["pair_match"], 4),
                            "ld_cost": round(base["logit_diff_recovered"] - s["replaced_alone"]["logit_diff_recovered"], 4),
                            "ko_cost": round(base["pair_match"] - ko["pair_match"], 4),
                            "ko_ld_cost": round(base["logit_diff_recovered"] - ko["logit_diff_recovered"], 4)}
            wkey = "w_model" if g == "full" else "w_graph"
            holds = all(v[wkey] > 0 and v["cost"] <= BAR for v in items.values())
            row[g] = {"items": items, "holds": holds if g == "full" or hd in in_graph else None}
        rows[hd] = row
    return rows


def group_verdict(res, tasks, rows):
    out = {}
    for g, per_task in res.items():
        wkey = "w_model" if g == "full" else "w_graph"
        active_rows = [r for r in rows.values() if g == "full" or r[g]["holds"] is not None]
        items = {}
        for t in tasks:
            sem, ko = per_task[t]["semantics"], per_task[t]["knockout"]["all"]
            base, rep = sem["graph_without_surrogates"], sem.get("all_selectors_replaced")
            if rep is None:
                continue
            items[t] = {"cost": round(base["pair_match"] - rep["pair_match"], 4),
                        "ld_cost": round(base["logit_diff_recovered"] - rep["logit_diff_recovered"], 4),
                        "ko_cost": round(base["pair_match"] - ko["pair_match"], 4),
                        "ko_ld_cost": round(base["logit_diff_recovered"] - ko["logit_diff_recovered"], 4),
                        "heads_w_pos": sum(r[g]["items"][t][wkey] > 0 for r in active_rows),
                        "n_heads": len(active_rows)}
        out[g] = {"items": items, "holds": bool(items) and bool(active_rows) and all(
            v["cost"] <= BAR and v["heads_w_pos"] == v["n_heads"] for v in items.values()),
                  "informative": any(v["ko_ld_cost"] >= 0.03 for v in items.values())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="pruning run (for --graphs run); else give --model")
    ap.add_argument("--model", default=None)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--semantics", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--graphs", default="run,full")
    ap.add_argument("--n_context", default="0,3")
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bos", type=int, default=None, help="1/0; default: the run's task_kwargs.bos, else 1 "
                    "(0 for models trained without <bos>, e.g. pdec.ppt runs)")
    ap.add_argument("--fit_seed", type=int, default=None,
                    help="if set, fit selector weights on disjoint train-split batches drawn with this seed")
    a = ap.parse_args()
    run = Path(a.run) if a.run else None
    cfg = json.loads((run / "args.json").read_text()) if run else {"model": a.model, "revision": a.revision}
    assert run or a.graphs == "full", "--graphs run needs --run"
    bos = bool(a.bos) if a.bos is not None else bool(cfg.get("task_kwargs", {}).get("bos", True))
    model, tok = load_model(cfg["model"], cfg["revision"], a.device, getattr(torch, cfg.get("dtype", "float32")))
    lt = layer_types(model)
    mod = load_module(a.semantics)
    nc = [int(x) for x in a.n_context.split(",")]
    tasks = a.tasks.split(",")
    heads = [(int(k[1:].split("H")[0]), int(k.split("H")[1])) for k in mod.SELECTORS]
    res = {}
    for g in a.graphs.split(","):
        init_task = make_task(tasks[0], tok, seed=1, heldout=True, n_context=nc, bos=bos)
        gm, gp, masks_fn, stage = load_graph(run, model, init_task, g)
        res[g] = {}
        for t in tasks:
            fit_batches = None
            if a.fit_seed is not None:
                fit_task = make_task(t, tok, seed=a.fit_seed, heldout=False, n_context=nc, bos=bos)
                fit_batches = [fit_task.batch(a.batch_size, model.device) for _ in range(a.n_batches)]
            task = make_task(t, tok, seed=4242, heldout=True, n_context=nc, bos=bos)
            sem = score_semantics(gm, gp, task, tok, mod, a.n_batches, a.batch_size, masks_fn,
                                  fit_batches=fit_batches)
            task = make_task(t, tok, seed=4242, heldout=True, n_context=nc, bos=bos)
            res[g][t] = {"semantics": sem, "knockout": knockout(gm, gp, masks_fn, task, heads, a.n_batches, a.batch_size),
                         "graph": "full model" if g == "full" else f"stage {stage}"}
            print(f"[{g}] {t}: graph pm {sem['graph_without_surrogates']['pair_match']:.3f}, all replaced "
                  f"{sem.get('all_selectors_replaced', {}).get('pair_match', float('nan')):.3f}, all knocked out "
                  f"{res[g][t]['knockout']['all']['pair_match']:.3f}", flush=True)
        del gm, gp
    out = {"run": str(run) if run else None, "model": cfg["model"], "layer_types": lt, "semantics": a.semantics,
           "tasks": tasks, "n_context": nc, "fit_seed": a.fit_seed, "bar": BAR, "results": res,
           "verdicts": verdicts(res, tasks, graph_heads(run) if run else set())}
    out["group"] = group_verdict(res, tasks, out["verdicts"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for hd, row in out["verdicts"].items():
        for g, v in row.items():
            c = next(iter(v["items"].values()))["concept"]
            verdict = {True: "HOLDS", False: "fails", None: "n/a (not in graph)"}[v["holds"]]
            print(f"{hd:7s} {c:24s} [{g:4s}] {verdict:5s} " + "  ".join(
                f"{t.replace('sva_', '').replace('blimp_', '')[:10]}: w {x['w_model' if g == 'full' else 'w_graph']:g} "
                f"cost {x['cost']:+.3f} ko {x['ko_cost']:+.3f} iou {x['iou_model' if g == 'full' else 'iou_graph']:.2f}"
                for t, x in v["items"].items()))
    for g, v in out["group"].items():
        print(f"group of {len(out['verdicts'])} [{g:4s}] {'HOLDS' if v['holds'] else 'fails'}"
              f"{'' if v['informative'] else ' (vacuous)'} " + "  ".join(
                  f"{t.replace('sva_', '').replace('blimp_', '')[:10]}: cost {x['cost']:+.3f} ko {x['ko_cost']:+.3f}/"
                  f"{x['ko_ld_cost']:+.3f} w>0 {x['heads_w_pos']}/{x['n_heads']}" for t, x in v["items"].items()))


if __name__ == "__main__":
    main()
