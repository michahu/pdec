from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from pdec.harness import load_module
from pdec.model_utils import load_model
from pdec.prune import pair_logits
from pdec.tasks import make_task

DEFAULT_SIGNALS = ("main", "latest", "here", "main_after_context", "bias_after_context")
NOUN_KEYS = ("main", "latest", "here", "main_after_context", "bias_after_context", "bias")
VERB_KEYS = ("main", "latest", "main_after_context", "bias_after_context", "bias")


def mcnemar_exact(b: int, c: int) -> dict:
    n = b + c
    if n == 0:
        p = 1.0
    else:
        k = min(b, c)
        log2 = math.log(2.0)
        terms = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) - n * log2 for j in range(k + 1)]
        m = max(terms)
        p = float(min(1.0, 2.0 * math.exp(m) * sum(math.exp(t - m) for t in terms)))
    return {"b_fitted_only": int(b), "c_baseline_only": int(c), "net_gain": int(b - c),
            "n_discordant": int(n), "p_two_sided": p}


def symbolic_weights(signals_order=DEFAULT_SIGNALS) -> dict:
    zero = {k: 0.0 for k in tuple(signals_order) + ("bias",)}
    return {"noun_here": {**zero, "latest": 1.0}, "verb_here": {**zero, "main": 1.0}, "pair_bias": {}}


def _design_row(rec: dict, non_ref_pairs: list[str]) -> np.ndarray:
    sig, regime, pair = rec["sig"], rec["regime"], rec["pair"]
    row = np.zeros(len(NOUN_KEYS) + len(VERB_KEYS) + len(non_ref_pairs), dtype=np.float64)
    if regime == "noun_here":
        for j, k in enumerate(NOUN_KEYS):
            row[j] = 1.0 if k == "bias" else float(sig[k])
    else:
        off = len(NOUN_KEYS)
        for j, k in enumerate(VERB_KEYS):
            row[off + j] = 1.0 if k == "bias" else float(sig[k])
    if pair in non_ref_pairs:
        row[len(NOUN_KEYS) + len(VERB_KEYS) + non_ref_pairs.index(pair)] = 1.0
    return row


def fit_readout_weights(records: list[dict], round_digits: int | None = 3) -> dict:
    valid = [r for r in records if r["sig"]["main"] and r["pair"] is not None]
    if not valid:
        raise ValueError("No valid singular/plural prompts with a detected main subject to fit readout.")
    pairs = sorted({r["pair"] for r in valid})
    ref_pair, non_ref = pairs[0], pairs[1:]
    X = np.stack([_design_row(r, non_ref) for r in valid])
    y = np.array([r["y_pl_minus_sg"] for r in valid], dtype=np.float64)
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)

    def fmt(v: float) -> float:
        v = float(v)
        return round(v, round_digits) if round_digits is not None else v

    off = len(NOUN_KEYS)
    noun_w = {k: fmt(theta[j]) for j, k in enumerate(NOUN_KEYS)}
    verb_w = {k: fmt(theta[off + j]) for j, k in enumerate(VERB_KEYS)}
    verb_w["here"] = 0.0
    pair_w = {ref_pair: 0.0, **{p: fmt(theta[off + len(VERB_KEYS) + j]) for j, p in enumerate(non_ref)}}
    return {
        "noun_here": {k: noun_w[k] for k in DEFAULT_SIGNALS + ("bias",)},
        "verb_here": {k: verb_w[k] for k in DEFAULT_SIGNALS + ("bias",)},
        "pair_bias": pair_w,
    }


def predict_score(rec: dict, weights: dict, signals_order=DEFAULT_SIGNALS) -> float | None:
    if not rec["sig"]["main"] or rec["pair"] is None:
        return None
    w = weights[rec["regime"]]
    return float(w["bias"] + sum(w[k] * rec["sig"][k] for k in signals_order)
                 + weights.get("pair_bias", {}).get(rec["pair"], 0.0))


def score_records(records: list[dict], weights: dict, signals_order=DEFAULT_SIGNALS) -> dict:
    n = len(records)
    per_row_match, signed_confs, lds, ys, preds = [], [], [], [], []
    n_answered = 0
    errors, err_hits = 0, 0
    for r in records:
        score = predict_score(r, weights, signals_order)
        ld = r["ld_good_minus_bad"]
        lds.append(ld)
        if score is None:
            per_row_match.append(False)
            signed_confs.append(0.0)
            if ld <= 0:
                errors += 1
            continue
        n_answered += 1
        pred_plural = score > 0
        pred_good = pred_plural == r["good_is_plural"]
        model_good = ld > 0
        per_row_match.append(pred_good == model_good)
        signed_confs.append(abs(score) if pred_good else -abs(score))
        ys.append(r["y_pl_minus_sg"])
        preds.append(score)
        if ld <= 0:
            errors += 1
            err_hits += int(not pred_good)
    x, y_ld = np.asarray(signed_confs, float), np.asarray(lds, float)
    corr = float(np.corrcoef(x, y_ld)[0, 1]) if n > 1 and x.std() > 0 and y_ld.std() > 0 else float("nan")
    if preds:
        yp, yt = np.asarray(preds, float), np.asarray(ys, float)
        ss_tot = float(((yt - yt.mean()) ** 2).sum())
        r2 = float(1.0 - ((yt - yp) ** 2).sum() / ss_tot) if ss_tot > 1e-12 else float("nan")
    else:
        r2 = float("nan")
    return {
        "n": n,
        "match": sum(per_row_match) / max(n, 1),
        "coverage": n_answered / max(n, 1),
        "logit_diff_corr": corr,
        "r2_pl_minus_sg": r2,
        "n_model_errors": errors,
        "match_on_model_errors": err_hits / errors if errors else None,
        "_per_row_match": per_row_match,
    }


@torch.no_grad()
def collect_records(model, tok, task, mod, n_batches: int, batch_size: int) -> list[dict]:
    dev = model.device
    records = []
    for _ in range(n_batches):
        input_ids, labels, valid, alts = task.batch(batch_size, dev)
        ld = pair_logits(model(input_ids).logits, labels, alts)
        ld = (ld[:, 0] - ld[:, 1]).tolist()
        sel = labels[:, 1:] != -100
        good_ids, bad_ids = labels[:, 1:][sel].tolist(), alts[:, 1:][sel].tolist()
        for b in range(input_ids.size(0)):
            T = int(valid[b].sum())
            tokens = [tok.decode([t]) for t in input_ids[b, :T - 1].tolist()]
            good, bad = tok.decode([good_ids[b]]), tok.decode([bad_ids[b]])
            g_pl, b_pl = mod.verb_is_plural(good), mod.verb_is_plural(bad)
            if g_pl == b_pl:
                pair, y_pl = None, 0.0
            else:
                plural, singular = (good, bad) if g_pl else (bad, good)
                pair = f"{singular.strip()}/{plural.strip()}"
                y_pl = float(ld[b]) if g_pl else float(-ld[b])
            sig, regime = mod.signals(tokens)
            records.append({
                "sig": sig,
                "regime": regime,
                "pair": pair,
                "good_is_plural": g_pl,
                "ld_good_minus_bad": float(ld[b]),
                "y_pl_minus_sg": y_pl,
            })
    return records


def evaluate_split(records: list[dict], fitted_weights: dict, signals_order=DEFAULT_SIGNALS) -> dict:
    fitted = score_records(records, fitted_weights, signals_order)
    sym = score_records(records, symbolic_weights(signals_order), signals_order)
    oracle_match = [r["ld_good_minus_bad"] > 0 for r in records]
    oracle_acc = sum(oracle_match) / max(len(records), 1)
    fit_m, sym_m = fitted.pop("_per_row_match"), sym.pop("_per_row_match")
    mc_oracle = mcnemar_exact(sum(a and not o for a, o in zip(fit_m, oracle_match)),
                              sum(o and not a for a, o in zip(fit_m, oracle_match)))
    mc_sym = mcnemar_exact(sum(a and not s for a, s in zip(fit_m, sym_m)),
                           sum(s and not a for a, s in zip(fit_m, sym_m)))
    return {
        "fitted": fitted,
        "symbolic": sym,
        "oracle_grammar": {"match": oracle_acc, "n": len(records), "match_on_model_errors": 0.0},
        "mcnemar_vs_oracle_grammar": mc_oracle,
        "mcnemar_vs_symbolic": mc_sym,
    }


def main():
    ap = argparse.ArgumentParser(description="Fit 14-parameter SVA readout on train split and evaluate on held-out test split.")
    ap.add_argument("--run", default=None, help="optional pruning run dir (reads model/revision/bos from args.json)")
    ap.add_argument("--model", default=None, help="HF model name or local checkpoint path (default: EleutherAI/pythia-160m)")
    ap.add_argument("--revision", default=None, help="optional HF revision (e.g. step143000)")
    ap.add_argument("--program", default="programs/pythia160m_sva/program.py",
                    help="program module defining signals() and verb_is_plural()")
    ap.add_argument("--task", default="sva_all")
    ap.add_argument("--n_context", default="0,3")
    ap.add_argument("--bos", type=int, default=None, help="1/0; default: run's task_kwargs.bos, else 1 (0 for pdec.ppt)")
    ap.add_argument("--seed", type=int, default=0, help="train split RNG seed (heldout=False)")
    ap.add_argument("--train_batches", type=int, default=32, help="number of train batches (32x32 = 1024 prompts)")
    ap.add_argument("--eval_seed", type=int, default=4242, help="test split RNG seed (heldout=True)")
    ap.add_argument("--eval_batches", type=int, default=32, help="number of held-out eval batches (32x32 = 1024; 128 -> 4096)")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None, help="optional path to write JSON results")
    a = ap.parse_args()

    cfg = json.loads((Path(a.run) / "args.json").read_text()) if a.run else {}
    model_name = a.model or cfg.get("model") or "EleutherAI/pythia-160m"
    revision = a.revision if a.revision is not None else cfg.get("revision")
    bos = bool(a.bos) if a.bos is not None else bool(cfg.get("task_kwargs", {}).get("bos", True))
    nc = [int(x) for x in a.n_context.split(",")]

    model, tok = load_model(model_name, revision, a.device)
    mod = load_module(a.program)
    signals_order = getattr(mod, "SIGNALS", DEFAULT_SIGNALS)

    train_task = make_task(a.task, tok, seed=a.seed, heldout=False, n_context=nc, bos=bos)
    eval_task = make_task(a.task, tok, seed=a.eval_seed, heldout=True, n_context=nc, bos=bos)
    train_recs = collect_records(model, tok, train_task, mod, a.train_batches, a.batch_size)
    eval_recs = collect_records(model, tok, eval_task, mod, a.eval_batches, a.batch_size)

    weights = fit_readout_weights(train_recs, round_digits=3)
    res = {
        "model": model_name,
        "revision": revision,
        "program": a.program,
        "task": a.task,
        "n_context": nc,
        "bos": bos,
        "seed": a.seed,
        "eval_seed": a.eval_seed,
        "train_n": len(train_recs),
        "eval_n": len(eval_recs),
        "weights": weights,
        "train": evaluate_split(train_recs, weights, signals_order),
        "test": evaluate_split(eval_recs, weights, signals_order),
    }

    print("WEIGHTS =", json.dumps(weights, indent=2))
    for split in ("train", "test"):
        sp = res[split]
        f, s, o = sp["fitted"], sp["symbolic"], sp["oracle_grammar"]
        mco, mcs = sp["mcnemar_vs_oracle_grammar"], sp["mcnemar_vs_symbolic"]
        err_s = "n/a" if f["match_on_model_errors"] is None else f"{f['match_on_model_errors']:.3f}"
        print(f"[{split:5s} n={f['n']}] fitted match={f['match']:.4f} (corr={f['logit_diff_corr']:.3f}, "
              f"R2={f['r2_pl_minus_sg']:.3f}, err_match={err_s}) | symbolic={s['match']:.4f} | oracle={o['match']:.4f}")
        print(f"  McNemar vs oracle_grammar: b={mco['b_fitted_only']} c={mco['c_baseline_only']} "
              f"(net {mco['net_gain']:+d}) p={mco['p_two_sided']:.4g}")
        print(f"  McNemar vs symbolic:       b={mcs['b_fitted_only']} c={mcs['c_baseline_only']} "
              f"(net {mcs['net_gain']:+d}) p={mcs['p_two_sided']:.4g}")

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
