import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from pdec import concepts as C
from pdec.graph import config_from_json, layer_keys
from pdec.harness import last_stage, load_graph
from pdec.model_utils import load_model
from pdec.tasks import make_task

ROLES = ["clause_subj", "main_subj_other", "other_nouns", "bos", "self", "prev", "rest"]


def roles_for(tokens, i):
    clause = C._clause_subject(tokens, i, embedded=True)
    main = C._clause_subject(tokens, i, embedded=False)
    s = C._sentence_start(tokens, i)
    nouns = {e for k in range(s, i + 1) if C._is_noun(tokens, k) and (e := C._word_end(tokens, k)) <= i}
    r = {"clause_subj": {clause} if clause is not None else set(),
         "main_subj_other": {main} if main is not None and main != clause else set(),
         "bos": {0}, "self": {i}, "prev": {i - 1} if i > 1 else set()}
    used = set().union(*r.values())
    r["other_nouns"] = nouns - used
    return r


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--task", default=None, help="score on another task (same n_context), e.g. sva_rc")
    ap.add_argument("--heads", default=None, help="comma-separated heads, e.g. L5H8,L6H4 (default: all kept heads)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = Path(a.run)
    cfg = json.loads((run / "args.json").read_text())
    meta = json.loads((run / f"stage{last_stage(run)}.json").read_text())
    model, tok = load_model(cfg["model"], cfg["revision"], a.device)
    gm, gp, masks_fn, _ = load_graph(run, model)
    config = config_from_json(meta["config_pruned"])
    heads = [(l, h) for l in layer_keys(config) for h, v in config[l]["v"].items() if v and l > 0]
    if a.heads:
        heads = [(int(x[1:].split("H")[0]), int(x.split("H")[1])) for x in a.heads.split(",")]
    task = make_task(a.task or cfg["task"], tok, seed=99, heldout=True,
                     objective=cfg.get("objective") if a.task in (None, cfg["task"]) else None, **cfg["task_kwargs"])
    mass = {src: defaultdict(lambda: defaultdict(float)) for src in ("graph", "model")}
    n = 0
    examples = defaultdict(list)
    for _ in range(a.n_batches):
        ids, labels, valid, _ = task.batch(a.batch_size, a.device)
        rec = {"_want": {"probs"}}
        gm(ids, masks_fn(ids.size(0)), gp, record=rec)
        att = torch.stack(model(ids, output_attentions=True).attentions)
        for b in range(ids.size(0)):
            T = int(valid[b].sum())
            i = T - 2
            tokens = [tok.decode([t]) for t in ids[b, :T].tolist()]
            roles = roles_for(tokens, i)
            n += 1
            for (l, h) in heads:
                for src, p in (("graph", rec[("probs", l)][b, h, i]), ("model", att[l, b, h, i])):
                    p = p[:T].float().cpu()
                    for role in ROLES[:-1]:
                        m = sum(p[k].item() for k in roles[role])
                        mass[src][f"L{l}H{h}"][role] += m
                    covered_idx = set().union(*roles.values())
                    covered = sum(p[k].item() for k in covered_idx)
                    mass[src][f"L{l}H{h}"]["rest"] += max(0.0, 1.0 - covered)
                if len(examples[f"L{l}H{h}"]) < 6:
                    p = rec[("probs", l)][b, h, i, :T]
                    top = p.topk(min(3, T))
                    examples[f"L{l}H{h}"].append("".join(tokens[max(1, i - 12):i + 1]).replace("\n", " ") + " -> " + ", ".join(
                        f"{tokens[k]!r}[{k}]:{w:.2f}" for w, k in zip(top.values.tolist(), top.indices.tolist())))
    out = {src: {hd: {r: v / n for r, v in d.items()} for hd, d in m.items()} for src, m in mass.items()}
    out["examples"] = examples
    Path(a.out or run / "role_mass.json").write_text(json.dumps(out, indent=1))
    print(f"{n} scored rows; attention mass by key role (graph | original model)")
    print("head    " + " ".join(f"{r:>16s}" for r in ROLES))
    for hd in out["graph"]:
        print(f"{hd:7s} " + " ".join(f"{out['graph'][hd][r]:7.2f} | {out['model'][hd][r]:5.2f}" for r in ROLES))
    for hd, ex in examples.items():
        print(f"\n{hd}:")
        for e in ex[:4]:
            print("  " + e)


if __name__ == "__main__":
    main()
