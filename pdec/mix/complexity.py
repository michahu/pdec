from __future__ import annotations

import io
import json
import lzma
import math
import tokenize
import zlib
from pathlib import Path

import numpy as np

LN2 = math.log(2)


def load_eval(run):
    rows = [json.loads(l) for l in (Path(run) / "eval.jsonl").read_text().splitlines() if l]
    steps = np.array([r["step"] for r in rows])
    skills = list(rows[0]["eval"])
    loss = np.array([[r["eval"][s]["loss"] for s in skills] for r in rows])
    acc = np.array([[r["eval"][s]["acc"] for s in skills] for r in rows])
    return steps, skills, loss, acc, rows


def first_step(steps, ok):
    idx = np.flatnonzero(ok)
    return int(steps[idx[0]]) if idx.size else None


def summarize_run(run):
    run = Path(run)
    cfg = json.loads((run / "args.json").read_text())
    steps, skills, loss, acc, _ = load_eval(run)
    K, B = len(skills), cfg["batch_size"]
    final_loss = loss[-1]

    dstep = np.diff(steps)
    mean_loss = loss.mean(1)
    seg = 0.5 * (loss[1:] + loss[:-1]) * dstep[:, None] * B / K / LN2
    seg_ex = 0.5 * ((loss - final_loss)[1:] + (loss - final_loss)[:-1]) * dstep[:, None] * B / K / LN2

    out = {"run": str(run), "policy": cfg["policy"], "seed": cfg["seed"], "skills": skills,
           "final": {s: {"loss": float(loss[-1, k]), "acc": float(acc[-1, k])} for k, s in enumerate(skills)},
           "target_area_abs_bits": {s: float(seg[:, k].sum()) for k, s in enumerate(skills)},
           "target_area_bits": {s: float(seg_ex[:, k].sum()) for k, s in enumerate(skills)},
           "steps_to_acc": {}}
    for thr in cfg.get("acc_thresholds", [0.5, 0.9, 0.99]):
        out["steps_to_acc"][str(thr)] = {s: first_step(steps, acc[:, k] >= thr) for k, s in enumerate(skills)}
        out["steps_to_acc"][str(thr)]["all"] = first_step(steps, acc.min(1) >= thr)
        out["steps_to_acc"][str(thr)]["mean"] = first_step(steps, acc.mean(1) >= thr)
    out["target_area_abs_bits"]["total"] = float(seg.sum())
    out["target_area_bits"]["total"] = float(seg_ex.sum())
    out["target_mean_loss_final"] = float(mean_loss[-1])

    tr = run / "train.npz"
    if tr.exists():
        z = np.load(tr)
        L, N = z["loss"], z["ntok"]
        excess = np.where(N > 0, np.nan_to_num(L) - final_loss[None], 0.0) * N / LN2
        out["stream_area_bits"] = {s: float(excess[:, k].sum()) for k, s in enumerate(skills)}
        out["stream_area_bits"]["total"] = float(excess.sum())
        out["stream_code_bits"] = float((np.nan_to_num(L) * N).sum() / LN2)
        out["samples_per_skill"] = {s: int(z["counts"][:, k].sum()) for k, s in enumerate(skills)}
        cum = np.concatenate([np.zeros((1, len(skills))), np.cumsum(z["counts"], 0)])
        out["samples_to_acc"] = {}
        for thr, d in out["steps_to_acc"].items():
            out["samples_to_acc"][thr] = {s: (int(cum[min(d[s], len(cum) - 1), k]) if d[s] is not None else None)
                                          for k, s in enumerate(skills)}
    return out


def strip_source(src: str) -> str:
    out, prev = [], tokenize.INDENT
    toks = tokenize.generate_tokens(io.StringIO(src).readline)
    last_line, last_col = -1, 0
    for tok_type, s, (sl, sc), (el, ec), _ in toks:
        if tok_type == tokenize.COMMENT:
            continue
        if tok_type == tokenize.STRING and prev in (tokenize.INDENT, tokenize.NEWLINE, tokenize.DEDENT):
            prev = tok_type
            continue
        if sl > last_line:
            last_col = 0
        if sc > last_col:
            out.append(" " * (sc - last_col) if sl == last_line else " " * sc)
        out.append(s)
        last_line, last_col = el, ec
        if tok_type not in (tokenize.NL,):
            prev = tok_type
    lines = [l.rstrip() for l in "".join(out).splitlines()]
    return "\n".join(l for l in lines if l.strip()) + "\n"


def _deflate(b: bytes) -> int:
    c = zlib.compressobj(9, zlib.DEFLATED, -15)
    return len(c.compress(b) + c.flush())


def description_length_bits(src: str, strip=True, prelude: str = "") -> dict:
    s = strip_source(src) if strip else src
    raw = s.encode()
    pre = (strip_source(prelude) if strip and prelude else prelude).encode()
    return {"chars": len(s), "bits_raw": 8 * len(raw), "bits_deflate": 8 * _deflate(raw),
            "bits_lzma": 8 * len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)),
            "bits_cond": 8 * (_deflate(pre + raw) - _deflate(pre)) if pre else 8 * _deflate(raw)}


def main():
    import argparse
    ap = argparse.ArgumentParser(description="summaries of training runs, or description lengths of programs")
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--dl", action="store_true", help="paths are program files: print description lengths")
    args = ap.parse_args()
    for p in args.paths:
        if args.dl:
            print(p, description_length_bits(Path(p).read_text()))
        else:
            s = summarize_run(p)
            (Path(p) / "summary.json").write_text(json.dumps(s, indent=2))
            print(json.dumps({k: s[k] for k in ("policy", "seed", "steps_to_acc", "target_area_bits")}, indent=1))


if __name__ == "__main__":
    main()
