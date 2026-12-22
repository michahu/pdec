from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..olmicro_hf import register_olmicro
from ..tasks import data_dir, make_task
from .formal import K, annotate, dyck_symbol_ids, encode_dyck_seq, k_dyck, shuffle_dyck

BOS = 0
PAIR_TASKS = ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc",
              "dyck_shuffle", "dyck_shuffle_seen", "dyck_nested", "dyck_nested_top"]


def bos_id_for(tok) -> int:
    for attr in ("bos_token_id", "eos_token_id"):
        v = getattr(tok, attr, None)
        if v is not None:
            return int(v[0] if isinstance(v, list) else v)
    return BOS


def pad_id_for(tok) -> int:
    v = getattr(tok, "pad_token_id", None)
    if v is not None:
        return int(v)
    return bos_id_for(tok)


def load_tokenizer(ckpt_dir=None, tokenizer_name=None):
    if tokenizer_name:
        return AutoTokenizer.from_pretrained(tokenizer_name)
    if ckpt_dir is not None:
        p = Path(ckpt_dir)
        if (p / "tokenizer.json").exists() or (p / "tokenizer_config.json").exists():
            return AutoTokenizer.from_pretrained(p)
    return AutoTokenizer.from_pretrained("EleutherAI/pythia-160m")


def checkpoints(run):
    out = []
    for d in Path(run, "ckpt").glob("step*"):
        m = re.fullmatch(r"step(\d+)", d.name)
        if m and (d / "config.json").exists():
            out.append((int(m.group(1)), d))
    return sorted(out)


def load(path, device):
    register_olmicro()
    m = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa")
    return m.to(device).eval()


def _batches(seqs, bz, pad_id=1):
    order = np.argsort([len(s) for s in seqs])
    for i in range(0, len(seqs), bz):
        idx = order[i:i + bz]
        T = max(len(seqs[j]) for j in idx)
        ids = torch.full((len(idx), T), pad_id, dtype=torch.long)
        mask = torch.zeros(len(idx), T, dtype=torch.bool)
        for r, j in enumerate(idx):
            ids[r, :len(seqs[j])] = torch.tensor(seqs[j])
            mask[r, :len(seqs[j])] = True
        yield idx, ids, mask


@torch.no_grad()
def seq_logprobs(model, seqs, bz=32, skip=0, pad_id=1):
    dev = model.device
    lp, n = np.zeros(len(seqs)), np.zeros(len(seqs))
    for idx, ids, mask in _batches(seqs, bz, pad_id=pad_id):
        ids, mask = ids.to(dev), mask.to(dev)
        logits = model(ids, attention_mask=mask.long()).logits[:, :-1].float()
        tok_lp = -F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
        m = mask[:, 1:].clone()
        m[:, :skip] = False
        lp[idx] = (tok_lp * m).sum(1).cpu().numpy()
        n[idx] = m.sum(1).cpu().numpy()
    return lp, n


def is_bos_run(run):
    return any(p.endswith("_bos") for p in Path(run).resolve().parts)


def c4_docs(path, tok, n_docs, bos=False):
    bos_id = bos_id_for(tok)
    seqs = []
    with gzip.open(path, "rt") as f:
        for line in f:
            ids = tok(json.loads(line)["text"], truncation=True, max_length=2048 - int(bos))["input_ids"]
            if len(ids) + int(bos) < 2:
                continue
            seqs.append(([bos_id] if bos else []) + ids)
            if len(seqs) >= n_docs:
                break
    return seqs


def formal_streams(tok, n, length=2048, seed=999, bos=False, k=K):
    rng = random.Random(seed)
    bos_id = bos_id_for(tok)
    out = {}
    for name, gen in (("shuffle", shuffle_dyck), ("nested", k_dyck)):
        syms = [gen(rng, length, k=k) for _ in range(n)]
        out[name] = (syms, [([bos_id] if bos else []) + encode_dyck_seq(tok, s, k=k) for s in syms])
    return out


@torch.no_grad()
def formal_metrics(model, streams, tok, bz=8, bos=False, k=K):
    o = int(bos)
    dev = model.device
    sym_ids, _ = dyck_symbol_ids(tok, k=k)
    close_ids = torch.tensor([sym_ids[t + k] for t in range(k)], device=dev)
    res = {}
    for name, (syms, seqs) in streams.items():
        tot_loss = tot_n = legal = n_pos = 0.0
        for i in range(0, len(seqs), bz):
            ids = torch.tensor(seqs[i:i + bz], device=dev)
            logits = model(ids).logits[:, o:-1].float()
            ce = F.cross_entropy(logits.transpose(1, 2), ids[:, o + 1:], reduction="none")
            tot_loss += ce.sum().item()
            tot_n += ce.numel()
            p_close = logits.softmax(-1)[..., close_ids]
            batch_syms = syms[i:i + bz]
            if name == "nested":
                ok_np = np.zeros((len(batch_syms), len(batch_syms[0]) - 1, k), dtype=bool)
                for bi, seq in enumerate(batch_syms):
                    top = annotate(seq, k=k, nested=True)["top"][:-1]
                    vt = np.flatnonzero(top >= 0)
                    ok_np[bi, vt, np.asarray(seq)[top[vt]]] = True
                ok = torch.as_tensor(ok_np, device=dev)
            else:
                s = torch.tensor(batch_syms, device=dev)
                is_open = (s < k).long()
                onehot = F.one_hot(s % k, k) * (2 * is_open - 1)[..., None]
                counts = onehot.cumsum(1)[:, :-1]
                ok = counts > 0
            has = ok.any(-1)
            frac = (p_close * ok).sum(-1) / p_close.sum(-1).clamp_min(1e-12)
            legal += frac[has].sum().item()
            n_pos += has.sum().item()
        res[name] = {"loss": tot_loss / tot_n, "legal_close": legal / max(n_pos, 1)}
    return res


def blimp_pairs(tok, per_paradigm, bos=False):
    bos_id = bos_id_for(tok)
    rows = []
    if per_paradigm <= 0:
        return rows
    for f in sorted((data_dir() / "blimp").glob("*.jsonl")):
        lines = [json.loads(l) for l in f.read_text().splitlines() if l][:per_paradigm]
        for r in lines:
            rows.append((r["UID"], r["linguistics_term"], ([bos_id] if bos else []) + tok(r["sentence_good"])["input_ids"],
                         ([bos_id] if bos else []) + tok(r["sentence_bad"])["input_ids"]))
    return rows


def blimp_metrics(model, rows, bz=128, pad_id=1):
    if not rows:
        return {"overall": float("nan"), "by_term": {}, "by_uid": {}}
    good, _ = seq_logprobs(model, [r[2] for r in rows], bz, pad_id=pad_id)
    bad, _ = seq_logprobs(model, [r[3] for r in rows], bz, pad_id=pad_id)
    ok = good > bad
    by_uid, by_term = defaultdict(list), defaultdict(list)
    for r, o in zip(rows, ok):
        by_uid[r[0]].append(o)
        by_term[r[1]].append(o)
    uid = {k: float(np.mean(v)) for k, v in by_uid.items()}
    return {"overall": float(np.mean(list(uid.values()))), "by_term": {k: float(np.mean(v)) for k, v in by_term.items()},
            "by_uid": uid}


@torch.no_grad()
def pair_metrics(model, task, bz=128, pad_id=1):
    dev = model.device
    lds = []
    items = task.items
    for i in range(0, len(items), bz):
        chunk = items[i:i + bz]
        seqs = [it[0] for it in chunk]
        last = torch.tensor([len(s) - 1 for s in seqs], device=dev)
        g = torch.tensor([c[1] for c in chunk], device=dev)
        b = torch.tensor([c[2] for c in chunk], device=dev)
        T = max(map(len, seqs))
        ids = torch.full((len(seqs), T), pad_id, dtype=torch.long, device=dev)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s, device=dev)
        logits = model(ids).logits.float()[torch.arange(len(seqs), device=dev), last]
        lds.append((logits.gather(1, g[:, None]) - logits.gather(1, b[:, None]))[:, 0].cpu())
    ld = torch.cat(lds)
    return {"acc": (ld > 0).float().mean().item(), "logit_diff": ld.mean().item(), "n": len(ld)}


def evaluated_steps(path, config):
    done = set()
    if path.exists():
        with path.open() as rows:
            for line in rows:
                row = json.loads(line)
                if row.get("eval_config") != config:
                    raise ValueError(f"Missing or different evaluation settings in {path}. Use --out with a new path.")
                done.add(row["step"])
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default=None, help="comma-separated subset of checkpoint steps")
    ap.add_argument("--c4_val", default=None, help="default: $PDEC_PPT_ROOT/data/c4_raw/c4-validation.00000-of-00008.json.gz")
    ap.add_argument("--tokenizer", default=None, help="tokenizer name/path (default: load from checkpoint dir)")
    ap.add_argument("--n_c4", type=int, default=512)
    ap.add_argument("--n_formal", type=int, default=32)
    ap.add_argument("--blimp_per_paradigm", type=int, default=1000)
    ap.add_argument("--pair_tasks", default=",".join(PAIR_TASKS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--bos", action="store_true", help="default: on for runs under runs/<recipe>_bos/")
    ap.add_argument("--out", type=Path, help="evaluation JSONL path (default: RUN/evals.jsonl)")
    args = ap.parse_args()

    import os
    run = Path(args.run)
    out = args.out or run / "evals.jsonl"
    ppt_root = os.environ.get("PDEC_PPT_ROOT") or os.environ.get("PPT_ROOT", ".")
    c4_path = Path(args.c4_val or os.path.join(ppt_root, "data/c4_raw/c4-validation.00000-of-00008.json.gz"))
    bos = args.bos or is_bos_run(run)
    config = dict(run=str(run.resolve()), bos=bos, tokenizer=args.tokenizer, n_c4=args.n_c4,
                  c4_val=str(c4_path.resolve()), n_formal=args.n_formal, data_dir=str(data_dir().resolve()),
                  blimp_per_paradigm=args.blimp_per_paradigm, pair_tasks=args.pair_tasks)
    done = evaluated_steps(out, config)
    want = None if args.steps is None else {int(s) for s in args.steps.split(",")}
    todo = [(s, d) for s, d in checkpoints(run) if s not in done and (want is None or s in want)]
    if not todo:
        print("nothing to do")
        return
    tok = load_tokenizer(todo[0][1], args.tokenizer)
    pad_id = pad_id_for(tok)
    out.parent.mkdir(parents=True, exist_ok=True)
    print("bos:", bos, "pad_id:", pad_id)
    c4 = c4_docs(c4_path, tok, args.n_c4, bos)
    streams = formal_streams(tok, args.n_formal, bos=bos)
    blimp = blimp_pairs(tok, args.blimp_per_paradigm, bos)
    tasks = {n: make_task(n, tok, heldout=True, bos=bos) for n in args.pair_tasks.split(",") if n}
    for step, d in todo:
        t0 = time.time()
        model = load(d, args.device)
        lp, n = seq_logprobs(model, c4, 16, skip=int(bos), pad_id=pad_id)
        row = {"step": step, "eval_config": config, "bos": bos, "c4_loss": float(-lp.sum() / n.sum()),
               "formal": formal_metrics(model, streams, tok, bos=bos),
               "blimp": blimp_metrics(model, blimp, pad_id=pad_id),
               "pairs": {k: pair_metrics(model, t, pad_id=pad_id) for k, t in tasks.items()}}
        with open(out, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"step {step} ({time.time() - t0:.0f}s) c4 {row['c4_loss']:.3f} blimp {row['blimp']['overall']:.3f} "
              f"shuffle legal {row['formal']['shuffle']['legal_close']:.3f} "
              + " ".join(f"{k}:{v['acc']:.2f}" for k, v in row["pairs"].items()), flush=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
