from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn as nn

from .model_utils import backbone, load_model


class SAE(nn.Module):
    def __init__(self, D, n_features, scale=1.0, k=0):
        super().__init__()
        self.k = k
        self.W_enc = nn.Parameter(torch.empty(n_features, D))
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.W_dec = nn.Parameter(torch.empty(D, n_features))
        self.b_dec = nn.Parameter(torch.zeros(D))
        self.register_buffer("scale", torch.tensor(float(scale)))
        nn.init.kaiming_uniform_(self.W_dec)
        self.normalize_decoder_()
        self.W_enc.data = self.W_dec.data.T.clone()

    @torch.no_grad()
    def normalize_decoder_(self):
        self.W_dec.data /= self.W_dec.data.norm(dim=0, keepdim=True).clamp_min(1e-8)

    def encode(self, x):
        return self._sparsify(torch.relu((x / self.scale - self.b_dec) @ self.W_enc.T + self.b_enc))

    def _sparsify(self, pre):
        if not self.k:
            return pre
        v, i = pre.topk(self.k, dim=-1)
        return torch.zeros_like(pre).scatter_(-1, i, v)

    def decode(self, f):
        return (f @ self.W_dec.T + self.b_dec) * self.scale

    def forward(self, x):
        f = self.encode(x)
        return self.decode(f), f

    def save(self, path, **meta):
        torch.save({"state": self.state_dict(), "D": self.W_dec.size(0), "n_features": self.W_dec.size(1),
                    "k": self.k, **meta}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        obj = torch.load(path, map_location=device, weights_only=False)
        sae = cls(obj["D"], obj["n_features"], k=obj.get("k", 0)).to(device)
        sae.load_state_dict(obj["state"])
        return sae, obj


class TaskStream:

    def __init__(self, tokenizer, task, task_kwargs=None, heldout=False, seed=0):
        from .tasks import make_task
        self.task = make_task(task, tokenizer, seed=seed + (7919 if heldout else 0), heldout=heldout,
                              **(task_kwargs or {}))

    def batch(self, bz, device):
        return self.task.batch(bz, device)[0]


def is_synthetic(task_name):
    return str(task_name).startswith("synth")


def load_saes(sae_dir, device="cpu"):
    out = {}
    for p in sorted(Path(sae_dir).glob("sae_l*.pt")):
        out[int(p.stem[5:])] = SAE.load(p, device)[0].eval()
    return out


class TokenStream:

    def __init__(self, tokenizer, dataset="NeelNanda/pile-10k", seq_len=128, heldout=False, seed=0):
        from datasets import load_dataset
        ds = load_dataset(dataset, split="train")
        self.tokens = []
        for i, d in enumerate(ds):
            if (i % 10 == 0) == heldout:
                self.tokens.extend(tokenizer(d["text"])["input_ids"] + [tokenizer.eos_token_id])
        self.bos, self.seq_len = tokenizer.eos_token_id, seq_len
        self.rng = random.Random(seed)

    def batch(self, bz, device):
        rows = []
        for _ in range(bz):
            s = self.rng.randrange(0, len(self.tokens) - self.seq_len)
            rows.append([self.bos] + self.tokens[s:s + self.seq_len - 1])
        return torch.tensor(rows, device=device)


@torch.no_grad()
def mlp_outputs(model, input_ids, layers):
    acts, hooks = {}, []
    for l in layers:
        def fn(module, inp, out, l=l):
            acts[l] = out.detach()
        hooks.append(backbone(model).layers[l].mlp.register_forward_hook(fn))
    try:
        model(input_ids)
    finally:
        for h in hooks:
            h.remove()
    return acts


def train(args):
    torch.manual_seed(args.seed)
    revision = None if str(args.revision).lower() == "none" else args.revision
    model, tok = load_model(args.model, revision, args.device)
    L, D = model.config.num_hidden_layers, model.config.hidden_size
    layers = list(range(L)) if args.layers == "all" else [int(x) for x in args.layers.split(",")]
    if args.task:
        kw = json.loads(args.task_kwargs) if args.task_kwargs else {}
        stream = TaskStream(tok, args.task, kw, seed=args.seed)
        held = TaskStream(tok, args.task, kw, heldout=True, seed=args.seed + 1)
    else:
        stream = TokenStream(tok, seq_len=args.seq_len, seed=args.seed)
        held = TokenStream(tok, seq_len=args.seq_len, heldout=True, seed=args.seed + 1)
    dev = model.device
    per_batch = args.seqs_per_batch * (stream.batch(1, dev).size(1) - 1)

    sample = mlp_outputs(model, stream.batch(256, dev), layers)
    scales = {l: (sample[l][:, 1:].pow(2).sum(-1).mean() / D).sqrt().item() for l in layers}
    saes = {l: SAE(D, args.expansion * D, scales[l], k=args.k).to(dev) for l in layers}
    for l in layers:
        saes[l].b_dec.data = sample[l][:, 1:].reshape(-1, D).mean(0) / scales[l]
    del sample
    opts = {l: torch.optim.Adam(saes[l].parameters(), lr=args.lr, betas=(0.9, 0.999)) for l in layers}
    fired = {l: torch.zeros(args.expansion * D, dtype=torch.bool, device=dev) for l in layers}
    n_steps = args.tokens // per_batch
    warm = max(1, int(0.05 * n_steps))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(n_steps):
        acts = mlp_outputs(model, stream.batch(args.seqs_per_batch, dev), layers)
        l1 = args.l1 * min(1.0, (step + 1) / warm)
        for l in layers:
            x = acts[l][:, 1:].reshape(-1, D) / saes[l].scale
            f = saes[l]._sparsify(torch.relu((x - saes[l].b_dec) @ saes[l].W_enc.T + saes[l].b_enc))
            xh = f @ saes[l].W_dec.T + saes[l].b_dec
            loss = (xh - x).pow(2).sum(-1).mean() + (0.0 if args.k else l1 * f.sum(-1).mean())
            opts[l].zero_grad()
            loss.backward()
            opts[l].step()
            saes[l].normalize_decoder_()
            fired[l] |= (f > 0).any(0)
        if (step + 1) % args.log_every == 0 or step + 1 == n_steps:
            m = evaluate_saes(model, saes, held, 4, args.seqs_per_batch)
            msg = " ".join(f"L{l}:fvu={m[l]['fvu']:.3f},l0={m[l]['l0']:.0f},dead={1 - fired[l].float().mean().item():.2f}"
                           for l in layers)
            print(f"step {step + 1}/{n_steps} ({time.time() - t0:.0f}s) {msg}", flush=True)
            for l in layers:
                fired[l].zero_()
    metrics = evaluate_saes(model, saes, held, 16, args.seqs_per_batch, dead=True)
    for l in layers:
        saes[l].save(out / f"sae_l{l}.pt", layer=l, model=args.model, revision=args.revision, l1=args.l1,
                     tokens=args.tokens, metrics=metrics[l])
    name = "metrics.json" if args.layers == "all" else f"metrics_l{args.layers.replace(',', '-')}.json"
    (out / name).write_text(json.dumps({"args": vars(args), "layers": metrics}, indent=1))
    print(json.dumps(metrics, indent=1))


@torch.no_grad()
def evaluate_saes(model, saes, stream, n_batches, bz, dead=False):
    s = {l: {"se": 0.0, "var": 0.0, "l0": 0.0, "n": 0} for l in saes}
    fired = {l: None for l in saes}
    for _ in range(n_batches):
        acts = mlp_outputs(model, stream.batch(bz, model.device), list(saes))
        for l, sae in saes.items():
            x = acts[l][:, 1:].reshape(-1, acts[l].size(-1))
            xh, f = sae(x)
            s[l]["se"] += (xh - x).pow(2).sum().item()
            s[l]["var"] += (x - x.mean(0)).pow(2).sum().item()
            s[l]["l0"] += (f > 0).sum().item()
            s[l]["n"] += x.size(0)
            if dead:
                fired[l] = (f > 0).any(0) | (fired[l] if fired[l] is not None else False)
    out = {}
    for l in saes:
        out[l] = {"fvu": s[l]["se"] / max(s[l]["var"], 1e-12), "l0": s[l]["l0"] / max(s[l]["n"], 1)}
        if dead:
            out[l]["dead_frac"] = 1 - fired[l].float().mean().item()
    return out


def sae_replace(sae):
    def fn(y):
        xh = sae(y[:, 1:].to(sae.W_enc.dtype))[0].to(y.dtype)
        return torch.cat([y[:, :1], xh], 1)
    return fn


def eval_in_graph(args):
    from .graph import config_from_json, layer_keys
    from .harness import last_stage, load_graph
    from .prune import evaluate
    from .tasks import make_task
    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    meta = json.loads((run / f"stage{last_stage(run)}.json").read_text())
    model, tok = load_model(cfg["model"], cfg["revision"], args.device, getattr(torch, cfg.get("dtype", "float32")))
    gm, gp, ones, _ = load_graph(run, model)
    config = config_from_json(meta["config_pruned"])
    task = make_task(cfg["task"], tok, seed=4242, heldout=True, objective=cfg.get("objective"), **cfg["task_kwargs"])
    saes = load_saes(args.sae, model.device)
    mlps = [l for l in layer_keys(config) if config[l]["mlp"]]
    res = {"mlps": mlps, "graph": evaluate(gm, gp, ones, task, args.n_batches, args.batch_size)}
    for l in mlps:
        res[f"sae_mlp{l}"] = evaluate(gm, gp, ones, task, args.n_batches, args.batch_size,
                                      mlp_override={l: sae_replace(saes[l])})
    res["sae_all"] = evaluate(gm, gp, ones, task, args.n_batches, args.batch_size,
                              mlp_override={l: sae_replace(saes[l]) for l in mlps})
    dest = Path(args.out) if args.out else run / "sae_eval.json"
    dest.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def _ctx(tok, ids, pos, left=12, right=3):
    a = tok.decode(ids[max(1, pos - left):pos])
    return (a + "[[" + tok.decode([ids[pos]]) + "]]" + tok.decode(ids[pos + 1:pos + 1 + right])).replace("\n", "\\n")


def features_evidence(args):
    from collections import defaultdict
    from .graph import config_from_json, layer_keys
    from .harness import last_stage, load_graph
    from .prune import pair_logits
    from .tasks import make_task
    run = Path(args.run) if args.run else None
    if run is None and not args.out:
        raise ValueError("--out is required when --run is omitted")
    if run is None and (not args.model or not args.task):
        raise ValueError("--model and --task are required when --run is omitted")
    default_tk = {"n_context": [0, 3]} if str(args.task or "").startswith(("sva_", "blimp_")) else {}
    cfg = (json.loads((run / "args.json").read_text()) if run else
           {"model": args.model, "revision": args.revision, "task": args.task, "objective": None,
            "task_kwargs": default_tk})
    model, tok = load_model(cfg["model"], cfg["revision"], args.device, getattr(torch, cfg.get("dtype", "float32")))
    dev = model.device
    task = make_task(cfg["task"], tok, seed=4242, heldout=True, objective=cfg.get("objective"), **cfg["task_kwargs"])
    saes = load_saes(args.sae, dev)
    if run:
        meta = json.loads((run / f"stage{last_stage(run)}.json").read_text())
        gm, gp, masks_fn, _ = load_graph(run, model)
        config = config_from_json(meta["config_pruned"])
        mlps = [l for l in layer_keys(config) if config[l]["mlp"]]

        def forward(ids, overrides):
            return gm(ids, masks_fn(ids.size(0)), gp, mlp_override=overrides)
    else:
        mlps = sorted(saes)

        def forward(ids, overrides):
            hooks = [backbone(model).layers[l].mlp.register_forward_hook(lambda m, i, o, fn=fn: fn(o))
                     for l, fn in overrides.items()]
            try:
                return model(ids).logits
            finally:
                for h in hooks:
                    h.remove()
    F = next(iter(saes.values())).W_dec.size(1)
    attr = {l: torch.zeros(F, device=dev) for l in mlps}
    attr_abs = {l: torch.zeros(F, device=dev) for l in mlps}
    by_answer = {l: defaultdict(lambda: torch.zeros(F, device=dev)) for l in mlps}
    n_answer = defaultdict(int)
    task_top = {l: [] for l in mlps}
    n_ex = 0
    for _ in range(args.n_batches):
        input_ids, labels, valid, alts = task.batch(args.batch_size, dev)
        feats = {}

        def override(l):
            def fn(y):
                f = saes[l].encode(y.to(saes[l].W_enc.dtype)).detach().requires_grad_(True)
                feats[l] = f
                dec = saes[l].decode(f).to(y.dtype)
                if args.attr == "total":
                    return y + (dec - dec.detach())
                return dec + (y - dec).detach()
            return fn
        if mlps:
            with torch.enable_grad():
                logits = forward(input_ids, {l: override(l) for l in mlps})
                if alts is not None:
                    pl = pair_logits(logits, labels, alts)
                    metric = (pl[:, 0] - pl[:, 1]).sum()
                else:
                    sel = labels[:, 1:] != -100
                    metric = logits[:, :-1][sel].log_softmax(-1).gather(-1, labels[:, 1:][sel][:, None]).sum()
                grads = torch.autograd.grad(metric, [feats[l] for l in mlps], allow_unused=True)
                grads = [torch.zeros_like(feats[l]) if g is None else g for l, g in zip(mlps, grads)]
        else:
            grads = []
        pos_valid = valid.clone()
        pos_valid[:, 0] = False
        one_answer = (labels[:, 1:] != -100).sum(1) == 1
        ans = ([tok.decode([int(t)]) for t in labels[:, 1:][labels[:, 1:] != -100]]
               if alts is not None or bool(one_answer.all()) else None)
        for l, g in zip(mlps, grads):
            a = (feats[l] * g).detach() * pos_valid[..., None]
            attr[l] += a.sum((0, 1))
            attr_abs[l] += a.abs().sum((0, 1))
            fl = feats[l].detach().clone()
            fl[:, 0] = 0
            if ans is not None:
                for b, w in enumerate(ans):
                    T = int(valid[b].sum())
                    if T > 1:
                        by_answer[l][w] += fl[b, 1:T].max(0).values
            for b in range(input_ids.size(0)):
                T = int(valid[b].sum())
                task_top[l].append((input_ids[b, :T].tolist(), fl[b, :T].cpu()))
        if ans is not None:
            for w in ans:
                n_answer[w] += 1
        n_ex += input_ids.size(0)

    out = {"run": str(run) if run else None, "model": cfg["model"], "revision": cfg["revision"], "task": cfg["task"],
           "task_kwargs": cfg["task_kwargs"], "sae": args.sae, "mlps": mlps, "n_task_examples": n_ex, "layers": {}}
    corpus = (TaskStream(tok, cfg["task"], cfg["task_kwargs"], heldout=True, seed=1) if is_synthetic(cfg["task"])
              else TokenStream(tok, seq_len=64, heldout=True, seed=1))
    corpus_batches = [corpus.batch(32, dev) for _ in range(args.corpus_batches)]
    for l in mlps:
        top = attr_abs[l].topk(args.top).indices.tolist()
        rows = []
        best = {i: [] for i in top}
        for ids in corpus_batches:
            f = saes[l].encode(mlp_outputs(model, ids, [l])[l].to(saes[l].W_enc.dtype))[..., top]
            f[:, 0] = 0
            for k, i in enumerate(top):
                v, idx = f[..., k].flatten().topk(4)
                for vv, ii in zip(v.tolist(), idx.tolist()):
                    b, t = divmod(ii, ids.size(1))
                    best[i].append((vv, _ctx(tok, ids[b].tolist(), t)))
        for i in top:
            acts = [(float(fl[:, i].max()), int(fl[:, i].argmax()), ids) for ids, fl in task_top[l]]
            acts.sort(key=lambda x: -x[0])
            rows.append({
                "feature": i,
                "attribution": attr[l][i].item() / n_ex, "attribution_abs": attr_abs[l][i].item() / n_ex,
                "task_active_frac": sum(a[0] > 0 for a in acts) / max(len(acts), 1),
                "task_max_act_by_answer": {w: by_answer[l][w][i].item() / n_answer[w] for w in sorted(n_answer)},
                "task_top": [f"{a:.2f} {_ctx(tok, ids, t)}" for a, t, ids in acts[:6] if a > 0],
                "corpus_top": [f"{a:.2f} {c}" for a, c in sorted(best[i], key=lambda x: -x[0])[:8]],
            })
        total = attr_abs[l].sum().item()
        out["layers"][l] = {"attr_abs_share_of_top": attr_abs[l][top].sum().item() / max(total, 1e-12),
                            "features": rows}
    dest = Path(args.out) if args.out else run / "sae_features"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "features.json").write_text(json.dumps(out, indent=1))
    md = [f"# SAE features of the MLPs kept by {run}", "",
          f"SAE: {args.sae}. Attribution = activation x gradient of the task metric (logit difference good - bad on "
          f"minimal-pair tasks) inside the decompiled graph, per example. {n_ex} held-out task examples.", ""]
    for l, d in out["layers"].items():
        md += [f"## mlp-{l}  (top {args.top} features carry {d['attr_abs_share_of_top']:.0%} of |attribution|)", ""]
        for r in d["features"]:
            ba = ", ".join(f"{w!r}: {v:.2f}" for w, v in r["task_max_act_by_answer"].items())
            md += [f"### f{r['feature']}  attr {r['attribution']:+.3f} (|{r['attribution_abs']:.3f}|), "
                   f"active on {r['task_active_frac']:.0%} of task examples",
                   f"- max activation by answer token: {ba}" if ba else "",
                   "- task: " + " | ".join(r["task_top"][:4]),
                   "- corpus: " + " | ".join(r["corpus_top"][:6]), ""]
    (dest / "FEATURES.md").write_text("\n".join(md) + "\n")
    print("\n".join(md[:60]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--model", default="EleutherAI/pythia-160m")
    t.add_argument("--revision", default="step143000")
    t.add_argument("--out", required=True)
    t.add_argument("--layers", default="all")
    t.add_argument("--expansion", type=int, default=8)
    t.add_argument("--k", type=int, default=32, help="TopK SAE with this L0; 0 = ReLU + L1")
    t.add_argument("--l1", type=float, default=2.0, help="only used with --k 0")
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--tokens", type=int, default=50_000_000)
    t.add_argument("--seq_len", type=int, default=128)
    t.add_argument("--seqs_per_batch", type=int, default=32)
    t.add_argument("--log_every", type=int, default=500)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--task", default=None, help="train on this pdec.tasks task's sequences instead of the Pile "
                   "(toy models, e.g. synth)")
    t.add_argument("--task_kwargs", default=None, help='JSON, e.g. \'{"family": "lego", "family_kwargs": {"k": 5}}\'')
    t.add_argument("--device", default="cuda")
    e = sub.add_parser("eval")
    e.add_argument("--run", required=True)
    e.add_argument("--sae", required=True)
    e.add_argument("--n_batches", type=int, default=10)
    e.add_argument("--batch_size", type=int, default=128)
    e.add_argument("--out")
    e.add_argument("--device", default="cuda")
    f = sub.add_parser("features")
    f.add_argument("--run", default=None, help="pruning run (graph attribution); else --model/--task (original model)")
    f.add_argument("--model", default=None)
    f.add_argument("--revision", default=None)
    f.add_argument("--task", default=None)
    f.add_argument("--sae", required=True)
    f.add_argument("--top", type=int, default=12)
    f.add_argument("--n_batches", type=int, default=8)
    f.add_argument("--batch_size", type=int, default=64)
    f.add_argument("--corpus_batches", type=int, default=40)
    f.add_argument("--out")
    f.add_argument("--device", default="cuda")
    f.add_argument("--attr", choices=["direct", "total"], default="direct",
                   help="direct: gradient with every other layer's features held fixed (misses features whose effect "
                        "runs through a later MLP, e.g. toy graphs whose logits are read only from the last MLPs); "
                        "total: exact total gradient through later layers")
    args = ap.parse_args()
    {"train": train, "eval": eval_in_graph, "features": features_evidence}[args.cmd](args)


if __name__ == "__main__":
    main()
