import argparse
import json
from pathlib import Path

from pdec.forward import GraphModel, GraphParams
from pdec.graph import config_from_json
from pdec.model_utils import load_model
from pdec.prune import evaluate
from pdec.tasks import make_task

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("tasks")
ap.add_argument("--device", default="cpu")
ap.add_argument("--n_batches", type=int, default=6)
a = ap.parse_args()
run = Path(a.run)
cfg = json.loads((run / "args.json").read_text())
meta = json.loads((run / "stage3.json").read_text())
model, tok = load_model(cfg["model"], cfg["revision"], a.device)
gp, _ = GraphParams.load(run / "stage3.pt", device=a.device)
gm = GraphModel(model, config_from_json(meta["config_pruned"]), 3, "linear", gp.G)
out = {}
for t in a.tasks.split(","):
    for nc in ([0, 0], [0, 3]):
        task = make_task(t, tok, seed=7, heldout=True, n_context=nc, bos=cfg["task_kwargs"].get("bos", True))
        r = evaluate(gm, gp, lambda b: gm.all_on(b, a.device), task, a.n_batches, 64)
        out[f"{t}|n_context={nc[1]}"] = r
        print(f"{t:16s} n_context={nc}: pair_match={r['pair_match']:.3f} ld_rec={r['logit_diff_recovered']:.2f} "
              f"orig_acc={r['orig_pair_acc']:.3f}", flush=True)
(run / "transfer.json").write_text(json.dumps(out, indent=1))
