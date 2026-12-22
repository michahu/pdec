import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from behaviour import DOMAINS, PAIRS, checkpoints, eval_windows
from pdec.olmo_convert import TOKENIZER
from pdec.ppt.heads import (HeadAblator, descriptor_masses, drift, head_weights, load_eager,
                            pair_batch, text_inputs)
from pdec.tasks import make_task

STEPS = "0,512,1000,1500,2000,2500,3000,4000,5000,6000,8000,10000,15000,20000,30000,40000,50000"


@torch.no_grad()
def importance(model, pairs, texts):
    dev = model.device
    L, H = model.config.num_hidden_layers, model.config.num_attention_heads
    abl = HeadAblator(model)
    out, base = {}, {}

    def sweep(metric, valid, sign):
        abl.valid, abl.record, abl.target = valid, True, None
        b = metric()
        abl.record = False
        imp = np.zeros((L, H))
        for l in range(L):
            for h in range(H):
                abl.target = (l, h)
                imp[l, h] = sign * (metric() - b)
        abl.target = None
        return imp, b

    try:
        for name, (ids, valid, last, g, b) in pairs.items():
            def ld():
                lo = model(ids).logits.float()[torch.arange(ids.size(0), device=dev), last]
                return (lo.gather(1, g[:, None]) - lo.gather(1, b[:, None])).mean().item()
            out["imp_" + name], base[name] = sweep(ld, valid, -1.0)
        for d, x in texts.items():
            x = x.to(dev)

            def loss():
                lo = model(x).logits[:, :-1].float()
                return F.cross_entropy(lo.transpose(1, 2), x[:, 1:]).item()
            out["imp_loss_" + d], base["loss_" + d] = sweep(loss, torch.ones_like(x, dtype=torch.bool), 1.0)
    finally:
        abl.remove()
    return out, base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default=STEPS)
    ap.add_argument("--n_seq", type=int, default=32, help="descriptor sequences (c4)")
    ap.add_argument("--n_imp", type=int, default=16, help="sequences per domain for loss importance")
    ap.add_argument("--T", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from transformers import AutoTokenizer

    run = Path(a.run)
    keep = {int(s) for s in a.steps.split(",")}
    ck = [c for c in checkpoints(run) if c[0] in keep]
    assert ck and ck[0][0] == 0, f"{run}: no step-0 checkpoint among {[s for s, _ in ck]}"
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    wins = eval_windows(max(a.n_seq, a.n_imp))
    nl = text_inputs([w.tolist() for w in wins["c4"][:, :a.T]], a.T, a.n_seq)
    texts = {d: w[:a.n_imp, :a.T] for d, w in wins.items()}
    tasks = {n: make_task(n, tok, heldout=True) for n in PAIRS}

    ref = head_weights(load_eager(ck[0][1], "cpu"))
    res, meta = {}, {"chance": {}, "baselines": {}}
    for step, d in ck:
        t0 = time.time()
        model = load_eager(d, a.device)
        row = {}
        for k, v in descriptor_masses(model, *nl).items():
            if k.endswith("_base"):
                meta["chance"]["nl_" + k] = v
            else:
                row["nl_" + k] = v
        imp, base = importance(model, {n: pair_batch(t, model.device) for n, t in tasks.items()}, texts)
        row |= imp
        for k, v in base.items():
            meta["baselines"].setdefault(k, {})[str(step)] = v
        row |= drift(ref, head_weights(model))
        for k, v in row.items():
            res.setdefault(k, []).append(v)
        res.setdefault("steps", []).append(step)
        print(f"step {step} ({time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()
    np.savez_compressed(run / "heads.npz", **{k: np.array(v) for k, v in res.items()})
    meta |= {"pairs": PAIRS, "domains": DOMAINS, "T": a.T, "n_seq": a.n_seq, "n_imp": a.n_imp}
    (run / "heads_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    print("wrote", run / "heads.npz")


if __name__ == "__main__":
    main()
