import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from pdec.olmo_convert import TOKENIZER
from pdec.ppt.evals import blimp_metrics, blimp_pairs, pair_metrics
from pdec.tasks import make_task

DATA = os.environ.get("PDEC_OLMIX_DATA", "./data/datadecide")
MIX = Path(__file__).resolve().parents[2] / "configs/olmix/data-mixes"
DOMAINS = ["arxiv", "c4", "open_web_math", "reddit", "stackexchange"]
PAIRS = ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc"]


def checkpoints(run):
    base = Path(run, "llama") if Path(run, "llama").exists() else Path(run, "ckpts")
    out = []
    for d in base.glob("step*"):
        m = re.fullmatch(r"step(\d+)", d.name)
        if m and (d / "model.safetensors").exists():
            out.append((int(m.group(1)), d))
    return sorted(out)


def eval_windows(n_seq, seq_len=1024):
    out = {}
    for d in DOMAINS:
        rel = (MIX / f"{d}_eval.txt").read_text().split()[0]
        arr = np.memmap(Path(DATA, rel), dtype=np.uint16, mode="r")
        x = np.asarray(arr[: n_seq * seq_len], dtype=np.int64).reshape(n_seq, seq_len)
        assert x.max() < 50304, f"{d}: token id {x.max()} - wrong dtype?"
        out[d] = torch.from_numpy(x)
    return out


@torch.no_grad()
def domain_loss(model, wins, bz, dev):
    out = {}
    for d, x in wins.items():
        tot, n = 0.0, 0
        for i in range(0, len(x), bz):
            ids = x[i:i + bz].to(dev)
            lg = model(ids).logits[:, :-1].float()
            tot += F.cross_entropy(lg.reshape(-1, lg.size(-1)), ids[:, 1:].reshape(-1), reduction="sum").item()
            n += ids[:, 1:].numel()
        out[d] = tot / n
    return out


@torch.no_grad()
def induction(model, task, dev, n_batches=4, bz=32):
    hit = tot = loss = 0.0
    for _ in range(n_batches):
        ids, labels, _, _ = task.batch(bz, dev)
        lg = model(ids).logits[:, :-1].float()
        y = labels[:, 1:]
        m = y != -100
        hit += (lg.argmax(-1)[m] == y[m]).sum().item()
        loss += F.cross_entropy(lg[m], y[m], reduction="sum").item()
        tot += m.sum().item()
    return {"acc": hit / tot, "loss": loss / tot}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default=None)
    ap.add_argument("--n_seq", type=int, default=64)
    ap.add_argument("--blimp_per_paradigm", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--bz", type=int, default=16)
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(max(1, torch.get_num_threads()))
    run = Path(a.run)
    out = run / "behaviour.jsonl"
    done = {json.loads(l)["step"] for l in out.read_text().splitlines()} if out.exists() else set()
    want = None if a.steps is None else {int(s) for s in a.steps.split(",")}
    todo = [(s, d) for s, d in checkpoints(run) if s not in done and (want is None or s in want)]
    if not todo:
        print("nothing to do")
        return
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    assert tok.eos_token_id == 50279
    wins = eval_windows(a.n_seq)
    pairs = {n: make_task(n, tok, heldout=True) for n in PAIRS}
    blimp = blimp_pairs(tok, a.blimp_per_paradigm, False)
    for step, d in todo:
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="sdpa")
        model = model.to(a.device).eval()
        row = {"step": step, "domain_loss": domain_loss(model, wins, a.bz, a.device),
               "induction": induction(model, make_task("induction", tok), a.device),
               "pairs": {k: pair_metrics(model, t) for k, t in pairs.items()},
               "blimp": blimp_metrics(model, blimp)}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        dl = row["domain_loss"]
        print(f"step {step} ({time.time() - t0:.0f}s) loss " + " ".join(f"{k[:5]}:{v:.3f}" for k, v in dl.items())
              + f" | ind {row['induction']['acc']:.2f} | blimp {row['blimp']['overall']:.3f} | "
              + " ".join(f"{k}:{v['acc']:.2f}" for k, v in row["pairs"].items()), flush=True)
        del model


if __name__ == "__main__":
    main()
