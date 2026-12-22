from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .forward import GraphModel, GraphParams
from .graph import config_from_json, full_config_stage1
from .model_utils import Dims, load_model
from .prune import evaluate, load_stage, pair_logits
from .tasks import make_task
from .transitions import init_stage1_


class Context:
    def __init__(self, ids, tok):
        self.ids = np.asarray(ids)
        self.T = len(ids)
        self.tokens = [tok.decode([int(t)]) for t in ids]
        self.i = np.arange(self.T)[:, None]
        self.j = np.arange(self.T)[None, :]
        self.offset = self.i - self.j
        self.causal = self.j <= self.i
        self.prev_ids = np.concatenate([[-1], self.ids[:-1]])
        self.next_ids = np.concatenate([self.ids[1:], [-1]])


def load_module(path):
    if "concepts" not in sys.modules:
        from . import concepts as _concepts
        sys.modules["concepts"] = _concepts
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _surrogate(fn, input_ids, tok):
    out = []
    for row in input_ids.tolist():
        S = np.asarray(fn(Context(row, tok)), dtype=np.float64)
        unspec = np.isnan(S).all(-1, keepdims=True)
        out.append(np.where(unspec, np.nan, np.where(np.isfinite(S), S, -1e4)))
    return torch.tensor(np.stack(out), dtype=torch.float32, device=input_ids.device)


def _unspecified(S):
    return torch.isnan(S).all(-1)


def _probs(S, beta):
    T = S.size(-1)
    causal = torch.ones(T, T, dtype=torch.bool, device=S.device).tril()
    return (torch.nan_to_num(S, nan=0.0) * beta).masked_fill(~causal, float("-inf")).softmax(-1)


def _override(S, beta, strict=False):
    Q, unspec = _probs(S, beta), _unspecified(S)
    if not unspec.any():
        return Q
    if strict:
        bos = torch.zeros_like(Q)
        bos[..., 0] = 1.0
        return torch.where(unspec[..., None], bos, Q)
    return lambda l, h, P: torch.where(unspec[..., None], P, Q)


def _attn_sums(P, Q, qmask):
    n = int(qmask.sum().item())
    if n == 0:
        return 0.0, 0.0, 0
    iou = (torch.minimum(P, Q).sum(-1) / torch.maximum(P, Q).sum(-1))[qmask].sum().item()
    kl = (P * (P.clamp_min(1e-12).log() - Q.clamp_min(1e-12).log())).sum(-1)[qmask].sum().item()
    return iou, kl, n


def _attn_scores(P, Q, qmask):
    iou, kl, n = _attn_sums(P, Q, qmask)
    return (iou / n, kl / n) if n else (float("nan"), float("nan"))


BETAS = [0.03, 0.1, 0.3, 1, 2, 4, 8, 16, 32, 64, 128]
WEIGHTS = [0, 0.25, 0.5, 1, 2, 4, 8, 16, 32]


def _qmask(mod, valid, labels):
    qmask = valid.clone()
    qmask[:, 0] = False
    if getattr(mod, "ROWS", "all") == "scored":
        qmask[:, :-1] &= labels[:, 1:] != -100
        qmask[:, -1] = False
    return qmask


def last_stage(run):
    return max(s for s in (1, 2, 3) if (Path(run) / f"stage{s}.json").exists())


def load_graph(run, model, task=None, graph="run"):
    dev = model.device
    if graph == "full":
        dims = Dims.of(model)
        gcfg = full_config_stage1(dims.L, dims.H, dims.parallel, has_gate=dims.has_attn_gate, layer_types=dims.layer_types)
        gm = GraphModel(model, gcfg, 1, "real", 2)
        gp = gm.make_params()
        init_stage1_(gm, gp, task)
        return gm, gp, (lambda n: gm.all_on(n, dev)), 0
    run, stage = Path(run), last_stage(run)
    if stage == 3:
        meta = json.loads((run / "stage3.json").read_text())
        gp, _ = GraphParams.load(run / "stage3.pt", device=dev)
        gm = GraphModel(model, config_from_json(meta["config_pruned"]), 3, "linear", gp.G)
        return gm, gp, (lambda n: gm.all_on(n, dev)), 3
    gm, gp, mask, _, _ = load_stage(run, stage, model, {"ln_mode": "linear"})
    return gm, gp, (lambda n: mask.float()[None].expand(n, -1)), stage


@torch.no_grad()
def score_semantics(gm, gp, task, tok, mod, n_batches, bz, masks_fn=None, fit_batches=None):
    dev = gm.model.device
    masks_fn = masks_fn or (lambda n: gm.all_on(n, dev))
    res = {"terms": {}, "selectors": {}}
    terms = getattr(mod, "TERMS", {})
    sels = getattr(mod, "SELECTORS", {})
    batches = [task.batch(bz, dev) for _ in range(n_batches)]

    def _record(bs):
        out = []
        for input_ids, *_ in bs:
            rec = {"_want": {"probs", "terms"}}
            gm(input_ids, masks_fn(input_ids.size(0)), gp, record=rec)
            if sels:
                rec["model_probs"] = [a.detach() for a in gm.model(input_ids, output_attentions=True).attentions]
            out.append(rec)
        return out

    recs = _record(batches)
    if fit_batches is None:
        fit_data, fit_recs = batches, recs
    else:
        fit_data = [tuple(x.to(dev) if isinstance(x, torch.Tensor) else x for x in b) for b in fit_batches]
        if not fit_data:
            raise ValueError("fit_batches must be non-empty when provided")
        fit_recs = _record(fit_data)

    def _term_moments(bs, rs, fn, l, h, q, k, part):
        s_xy = s_xx = s_yy = 0.0
        for (input_ids, _, valid, _), rec in zip(bs, rs):
            tl, C = rec[("terms", l, h)]
            ti = tl.index((q, k, part))
            Y, X = C[ti].float(), _surrogate(fn, input_ids, tok)
            m = torch.ones_like(Y, dtype=torch.bool).tril() & valid[:, :, None] & valid[:, None, :]
            Y = torch.where(m, Y, 0.0)
            X = torch.where(m, X, 0.0)
            cnt = m.sum(-1, keepdim=True).clamp(min=1)
            Yc = torch.where(m, Y - Y.sum(-1, keepdim=True) / cnt, 0.0)
            Xc = torch.where(m, X - X.sum(-1, keepdim=True) / cnt, 0.0)
            s_xy += (Xc * Yc).sum().item()
            s_xx += (Xc * Xc).sum().item()
            s_yy += (Yc * Yc).sum().item()
        return s_xy, s_xx, s_yy

    for name, fn in terms.items():
        head, q, k, part = name.split("|")
        l, h = int(head[1:].split("H")[0]), int(head.split("H")[1])
        s_xy, s_xx, s_yy = _term_moments(batches, recs, fn, l, h, q, k, part)
        if fit_batches is None:
            f_xy, f_xx = s_xy, s_xx
        else:
            f_xy, f_xx, _ = _term_moments(fit_data, fit_recs, fn, l, h, q, k, part)
        a = f_xy / max(f_xx, 1e-12)
        sse = max(s_yy - 2 * a * s_xy + a * a * s_xx, 0.0)
        res["terms"][name] = {"r2_row_centered": 1 - sse / max(s_yy, 1e-12), "scale": a}

    overrides = {}
    for name, fn in sels.items():
        l, h = int(name[1:].split("H")[0]), int(name.split("H")[1])
        comps = list(fn) if isinstance(fn, (list, tuple)) else [fn]
        Cs = [[_surrogate(c, ids, tok) for ids, *_ in batches] for c in comps]
        qmasks = [_qmask(mod, valid, labels) for _, labels, valid, _ in batches]
        if fit_batches is None:
            Cs_fit, qmasks_fit = Cs, qmasks
        else:
            Cs_fit = [[_surrogate(c, ids, tok) for ids, *_ in fit_data] for c in comps]
            qmasks_fit = [_qmask(mod, valid, labels) for _, labels, valid, _ in fit_data]

        def score_split(ws, target, cs_use, qm_use, rs_use):
            iou_s = kl_s = 0.0
            n_rows = 0
            for bi, rec in enumerate(rs_use):
                S = sum(w * C[bi] for w, C in zip(ws, cs_use))
                P = rec[("probs", l)][:, h] if target == "graph" else rec["model_probs"][l][:, h].float()
                iou, kl, n = _attn_sums(P, _probs(S, 1.0), qm_use[bi] & ~_unspecified(S))
                iou_s += iou
                kl_s += kl
                n_rows += n
            return (iou_s / n_rows, kl_s / n_rows) if n_rows else (float("nan"), float("nan"))

        def fit_kl(ws, target):
            kl = score_split(ws, target, Cs_fit, qmasks_fit, fit_recs)[1]
            return kl if np.isfinite(kl) else float("inf")

        def fit_weights(target):
            if len(comps) == 1:
                return min([[b] for b in BETAS], key=lambda w: fit_kl(w, target))
            ws = [1.0] * len(comps)
            for _ in range(2):
                for ci in range(len(comps)):
                    ws[ci] = min(WEIGHTS, key=lambda w: fit_kl(ws[:ci] + [w] + ws[ci + 1:], target))
            return ws

        best_w = fit_weights("graph")
        g_iou, g_kl = score_split(best_w, "graph", Cs, qmasks, recs)
        S_batches = [sum(w * C[bi] for w, C in zip(best_w, Cs)) for bi in range(len(batches))]
        overrides[(l, h)] = S_batches
        model_w = fit_weights("model")
        m_iou, m_kl = score_split(model_w, "model", Cs, qmasks, recs)
        names = [getattr(c, "__name__", f"c{ci}") for ci, c in enumerate(comps)]
        spec_num = sum((qmasks[bi] & ~_unspecified(S_batches[bi])).sum().item() for bi in range(len(batches)))
        spec_den = sum(qmasks[bi].sum().item() for bi in range(len(batches)))
        res["selectors"][name] = {"weights": dict(zip(names, best_w)), "attn_iou": g_iou, "attn_kl": g_kl,
                                  "model_weights": dict(zip(names, model_w)), "model_attn_iou": m_iou,
                                  "model_attn_kl": m_kl, "rows_specified": float(spec_num / max(spec_den, 1))}

    def run_with(over, strict=False):
        total = defaultdict(float)
        for bi, b in enumerate(batches):
            ao = {lh: _override(S_list[bi], 1.0, strict) for lh, S_list in over.items()}
            single = _BatchTask(b, task.seq_level)
            r = evaluate(gm, gp, masks_fn, single, 1, b[0].size(0), attn_override=ao)
            for k, v in r.items():
                total[k] += v / len(batches)
        return dict(total)

    res["graph_without_surrogates"] = run_with({})
    for (l, h), v in overrides.items():
        sel = res["selectors"][f"L{l}H{h}"]
        sel["replaced_alone"] = run_with({(l, h): v})
        if sel["rows_specified"] < 1:
            sel["replaced_alone_strict"] = run_with({(l, h): v}, strict=True)
    if overrides:
        res["all_selectors_replaced"] = run_with(overrides)
        if any(s["rows_specified"] < 1 for s in res["selectors"].values()):
            res["all_selectors_replaced_strict"] = run_with(overrides, strict=True)
    return res


class _BatchTask:

    def __init__(self, b, seq_level):
        self.b, self.seq_level = b, seq_level

    def batch(self, bz, device):
        return self.b


@torch.no_grad()
def score_program(model, task, tok, mod, n_batches, bz):
    dev = model.device
    s = defaultdict(float)
    failures = []
    n_tok = n_seq = n_ans = 0
    for _ in range(n_batches):
        input_ids, labels, valid, _ = task.batch(bz, dev)
        pred_model = model(input_ids).logits.argmax(-1)
        for b in range(input_ids.size(0)):
            T = int(valid[b].sum())
            ids = input_ids[b, :T].tolist()
            tokens = [tok.decode([t]) for t in ids]
            out = mod.predict(tokens)
            seq_ok = True
            for t in range(T - 1):
                if labels[b, t + 1].item() == -100:
                    continue
                want = tok.decode([int(pred_model[b, t])])
                got = out[t] if t < len(out) else None
                n_tok += 1
                n_ans += got is not None
                ok = got == want
                s["match_tok"] += ok
                s["task_tok"] += got == tok.decode([int(labels[b, t + 1])])
                seq_ok &= ok
                if not ok and len(failures) < 15:
                    failures.append({"context": "".join(tokens[:t + 1])[-120:], "model": want, "program": got})
            n_seq += 1
            s["match_seq"] += seq_ok
    return {"match_tok": s["match_tok"] / max(n_tok, 1), "task_tok": s["task_tok"] / max(n_tok, 1),
            "coverage": n_ans / max(n_tok, 1), "match_seq": s["match_seq"] / max(n_seq, 1), "failures": failures}


@torch.no_grad()
def score_choice(model, task, tok, mod, n_batches, bz):
    dev = model.device
    rows, failures = [], []
    for _ in range(n_batches):
        input_ids, labels, valid, alts = task.batch(bz, dev)
        ld = pair_logits(model(input_ids).logits, labels, alts)
        ld = (ld[:, 0] - ld[:, 1]).tolist()
        sel = labels[:, 1:] != -100
        good, bad = labels[:, 1:][sel].tolist(), alts[:, 1:][sel].tolist()
        for b in range(input_ids.size(0)):
            T = int(valid[b].sum())
            tokens = [tok.decode([t]) for t in input_ids[b, :T - 1].tolist()]
            g, w = tok.decode([good[b]]), tok.decode([bad[b]])
            choice, conf = mod.choose(tokens, tuple(sorted((g, w))))
            signed = 0.0 if choice is None else (abs(float(conf)) if choice == g else -abs(float(conf)))
            rows.append((ld[b], choice, g, signed))
            if choice is not None and (choice == g) != (ld[b] > 0) and len(failures) < 15:
                failures.append({"context": "".join(tokens)[-120:], "model_prefers": g if ld[b] > 0 else w,
                                 "model_logit_diff": round(ld[b], 3), "program": choice})
    n = len(rows)
    answered = [r for r in rows if r[1] is not None]
    match = sum((r[1] == r[2]) == (r[0] > 0) for r in answered) / max(n, 1)
    errors = [r for r in rows if r[0] <= 0]
    x, y = torch.tensor([r[3] for r in rows]), torch.tensor([r[0] for r in rows])
    corr = torch.corrcoef(torch.stack([x, y]))[0, 1].item() if x.std() > 0 else float("nan")
    return {"match": match, "coverage": len(answered) / max(n, 1), "logit_diff_corr": corr,
            "n_model_errors": len(errors),
            "match_on_model_errors": (sum(r[1] is not None and r[1] != r[2] for r in errors) / len(errors)
                                      if errors else None),
            "oracle_grammar_baseline": {"match": sum(r[0] > 0 for r in rows) / max(n, 1),
                                        "logit_diff_corr": None, "match_on_model_errors": 0.0},
            "n": n, "failures": failures}


def _ranks(x):
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    xs = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def _auc(score, label):
    label = np.asarray(label, bool)
    n1, n0 = label.sum(), (~label).sum()
    if n1 == 0 or n0 == 0:
        return None
    return float((_ranks(score)[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def _spearman(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.std() == 0 or y.std() == 0:
        return None
    return float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])


@torch.no_grad()
def score_features(model, task, tok, mod, sae_dir, n_batches, bz, corpus_batches=8):
    from .sae import TokenStream, is_synthetic, load_saes, mlp_outputs
    feats = getattr(mod, "FEATURES", {})
    if not feats:
        return {}
    keys = {name: (int(name.split("/")[0].split("-")[1]), int(name.split("/f")[1])) for name in feats}
    layers = sorted({l for l, _ in keys.values()})
    saes = load_saes(sae_dir, model.device)
    sources = {"task": [(b[0], b[2]) for b in (task.batch(bz, model.device) for _ in range(n_batches))]}
    if not is_synthetic(getattr(task, "name", "")):
        corpus = TokenStream(tok, seq_len=64, heldout=True, seed=3)
        sources["corpus"] = [(ids, torch.ones_like(ids, dtype=torch.bool)) for ids in
                             (corpus.batch(16, model.device) for _ in range(corpus_batches))]
    res = {name: {} for name in feats}
    for src, batches in sources.items():
        acc = {name: ([], []) for name in feats}
        for ids, valid in batches:
            outs = mlp_outputs(model, ids, layers)
            act = {l: saes[l].encode(outs[l]) for l in layers}
            for b in range(ids.size(0)):
                T = int(valid[b].sum())
                ctx = Context(ids[b, :T].tolist(), tok)
                for name, fn in feats.items():
                    l, i = keys[name]
                    pred = np.asarray(fn(ctx), dtype=float)[1:T]
                    acc[name][0].extend(pred.tolist())
                    acc[name][1].extend(act[l][b, 1:T, i].tolist())
        for name, (pred, a) in acc.items():
            pred, a = np.asarray(pred), np.asarray(a)
            on, hit = a > 0, pred > 0.5
            res[name][src] = {
                "auc": _auc(pred, on), "spearman": _spearman(pred, a), "n": int(len(a)),
                "active_frac": float(on.mean()), "predicate_frac": float(hit.mean()),
                "precision": float((on & hit).sum() / max(hit.sum(), 1)), "recall": float((on & hit).sum() / max(on.sum(), 1))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--semantics")
    ap.add_argument("--program")
    ap.add_argument("--task", default=None)
    ap.add_argument("--task_kwargs", default=None, help='JSON kwargs for --task, e.g. \'{"n_context": [0, 3]}\'')
    ap.add_argument("--n_batches", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--sae", default=None, help="SAE dir for FEATURES (else SAE in semantics.py)")
    ap.add_argument("--graph", default="run", choices=["run", "full"],
                    help="run: the run's last completed stage; full: the unpruned original model")
    ap.add_argument("--fit_seed", type=int, default=None,
                    help="if set, fit selector weights on disjoint train-split batches drawn with this seed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    run = Path(args.run)
    cfg = json.loads((run / "args.json").read_text())
    model, tok = load_model(cfg["model"], cfg["revision"], args.device, getattr(torch, cfg.get("dtype", "float32")))
    task_name = args.task or cfg["task"]
    same = task_name == cfg["task"]
    kw = json.loads(args.task_kwargs) if args.task_kwargs else (cfg["task_kwargs"] if same else {})
    task = make_task(task_name, tok, seed=4242, heldout=True, objective=cfg.get("objective") if same else None, **kw)
    out = {"task": task_name, "revision": cfg["revision"]}
    if args.semantics:
        gm, gp, masks_fn, stage = load_graph(run, model, task, args.graph)
        out["graph"] = "full model" if args.graph == "full" else f"stage {stage}"
        mod = load_module(args.semantics)
        fit_batches = None
        if args.fit_seed is not None:
            fit_task = make_task(task_name, tok, seed=args.fit_seed, heldout=False,
                                 objective=cfg.get("objective") if same else None, **kw)
            fit_batches = [fit_task.batch(args.batch_size, model.device) for _ in range(args.n_batches)]
            out["fit_seed"] = args.fit_seed
        out["semantics"] = score_semantics(gm, gp, task, tok, mod, args.n_batches, args.batch_size, masks_fn,
                                           fit_batches=fit_batches)
        sae_dir = args.sae or getattr(mod, "SAE", None)
        if getattr(mod, "FEATURES", None) and sae_dir:
            out["semantics"]["features"] = score_features(model, task, tok, mod, sae_dir, args.n_batches, args.batch_size)
    if args.program:
        mod = load_module(args.program)
        score = score_choice if hasattr(mod, "choose") else score_program
        out["program"] = score(model, task, tok, mod, args.n_batches, args.batch_size)
    dest = Path(args.out) if args.out else run / "semantics" / "harness_results.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
