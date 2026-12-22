from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from ..harness import Context
from ..model_utils import load_model
from ..sae import load_saes, mlp_outputs
from ..tasks import make_task
from . import lego_concepts as LC

SKIP = {"role"}
SINGLE = {"token", "letter", "pos"}


def collect(model, tok, task, layers, saes, feats, n_batches, bz):
    F, A = [], {(l, i): [] for l in layers for i in feats[l]}
    for _ in range(n_batches):
        ids = task.batch(bz, model.device)[0]
        outs = mlp_outputs(model, ids, layers)
        acts = {l: saes[l].encode(outs[l]) for l in layers}
        for b in range(ids.size(0)):
            ctx = Context(ids[b].tolist(), tok)
            F.extend(LC.facts(ctx)[1:])
            for l in layers:
                a = acts[l][b, 1:, feats[l]].cpu().numpy()
                for k, i in enumerate(feats[l]):
                    A[(l, i)].append(a[:, k])
    return F, {key: np.concatenate(v) for key, v in A.items()}


def candidates(F, max_facts=2):
    roles = sorted({f["role"] for f in F})
    groups = {r: np.array([f["role"] == r for f in F]) for r in roles}
    groups["clause"] = np.array([f["role"] in LC.ROLES for f in F])
    groups["query"] = np.array([f["role"] in LC.QUERY_BLOCK for f in F])
    out = []
    for g, gm in groups.items():
        keys = sorted({k for f, m in zip(F, gm) if m for k in f if k not in SKIP})
        vals = {k: sorted({f[k] for f, m in zip(F, gm) if m and k in f}, key=str) for k in keys}
        col = {k: np.array([f.get(k) for f in F], dtype=object) for k in keys}
        out.append((g, {}, gm))
        for n in range(1, max_facts + 1):
            for ks in itertools.combinations(keys, n):
                if n > 1 and SINGLE & set(ks):
                    continue
                for vs in itertools.product(*(vals[k] for k in ks)):
                    m = gm.copy()
                    for k, v in zip(ks, vs):
                        m &= col[k] == v
                    if m.any():
                        out.append((g, dict(zip(ks, vs)), m))
    return out


def best_label(cands, M, active):
    pos, neg = active.sum(), (~active).sum()
    y = active.astype(np.float32)
    tp = np.concatenate([M[c:c + 1024].astype(np.float32) @ y for c in range(0, len(M), 1024)])
    fp = M.sum(1) - tp
    auc = 0.5 * (tp / max(pos, 1) + 1 - fp / max(neg, 1))
    j = int(auc.argmax())
    return j, float(auc[j]), float(tp[j] / max(M[j].sum(), 1)), float(tp[j] / max(pos, 1))


def where_what(F, act, groups, max_facts=2, min_gain=0.05):
    total = act.sum()
    groups = {**groups, "all": np.ones(len(F), dtype=bool)}
    share = {g: act[m].sum() / max(total, 1e-12) for g, m in groups.items()}
    g = max(share, key=lambda k: (share[k], -groups[k].sum()))
    for k in sorted(share, key=lambda k: groups[k].sum()):
        if share[k] >= 0.8:
            g = k
            break
    rows = np.nonzero(groups[g])[0]
    y = act[rows]
    sst = ((y - y.mean()) ** 2).sum()
    cv = float(y.std() / max(abs(y.mean()), 1e-12))
    if sst <= 1e-12:
        return g, float(share[g]), (), 1.0, cv
    mixed = g in ("clause", "query", "all")
    keys = sorted({k for i in rows for k in F[i] if k not in SKIP and not (mixed and k == "token")})
    keys = (["role"] if mixed else []) + keys
    best, best_eta = (), 0.0
    for n in range(1, max_facts + 1):
        for ks in itertools.combinations(keys, n):
            lab = [tuple(F[i].get(k) for k in ks) for i in rows]
            ssb = 0.0
            for v in set(lab):
                m = np.array([x == v for x in lab])
                ssb += m.sum() * (y[m].mean() - y.mean()) ** 2
            eta = ssb / sst
            if eta > best_eta + (min_gain if n > len(best) else 0):
                best, best_eta = ks, eta
    return g, float(share[g]), best, float(best_eta), cv


def src_of(role, conds):
    args = [repr(role)] + [f"{k}={v!r}" for k, v in conds.items()]
    return f"LC.position({', '.join(args)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--sae", required=True)
    ap.add_argument("--n_batches", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--top", type=int, default=12, help="features per MLP (from sae_features/features.json)")
    ap.add_argument("--bar", type=float, default=0.85)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--features_dir", default=None, help="pdec.sae features output (default <run>/sae_features)")
    ap.add_argument("--out_semantics", default=None, help="default <run>/semantics/features.py")
    a = ap.parse_args()
    run = Path(a.run)
    fdir = Path(a.features_dir) if a.features_dir else run / "sae_features"
    cfg = json.loads((run / "args.json").read_text())
    fj = json.loads((fdir / "features.json").read_text())
    model, tok = load_model(cfg["model"], cfg.get("revision"), a.device,
                            dtype=getattr(torch, cfg.get("dtype", "float32")))
    task = make_task(cfg["task"], tok, seed=4243, heldout=True, objective=cfg.get("objective"), **cfg["task_kwargs"])
    layers = [int(l) for l in fj["layers"]]
    feats = {l: [r["feature"] for r in fj["layers"][str(l)]["features"][: a.top]] for l in layers}
    attr = {(l, r["feature"]): r["attribution_abs"] for l in layers for r in fj["layers"][str(l)]["features"]}
    saes = load_saes(a.sae, model.device)
    with torch.no_grad():
        F, A = collect(model, tok, task, layers, saes, feats, a.n_batches, a.batch_size)
    cands = candidates(F)
    M = np.stack([m for *_, m in cands])
    groups = {g: m for g, conds, m in cands if not conds}
    res, lines = {}, []
    md = [f"# SAE feature labels for {run}", "",
          f"SAE {a.sae}; held-out task data, original model; {len(F)} positions. Label = the position predicate with "
          f"the highest AUC for 'feature active' over {len(cands)} candidates (role x up to two facts).", "",
          "where = role group with most of the activation mass (share); what = facts explaining the activation "
          "within it (eta^2); CV = coefficient of variation there. explained: share >= 0.8 and (eta^2 >= 0.7 or "
          "CV < 0.25).", "",
          "| feature | |attr| | active | label | AUC | where (share) | what (eta^2) | CV | explained |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (l, i), act in A.items():
        on = act > 0
        if not on.any():
            continue
        j, auc, prec, rec = best_label(cands, M, on)
        role, conds, _ = cands[j]
        name = f"mlp-{l}/f{i}"
        g, share, what, eta, cv = where_what(F, act, groups)
        explained = share >= 0.8 and (eta >= 0.7 or cv < 0.25)
        res[name] = {"label": src_of(role, conds), "auc": auc, "precision": prec, "recall": rec,
                     "active_frac": float(on.mean()), "attribution_abs": attr.get((l, i)),
                     "where": g, "share": share, "what": list(what), "eta2": eta, "cv": cv, "explained": explained}
        md.append(f"| {name} | {attr.get((l, i), 0):.3f} | {on.mean():.0%} | `{src_of(role, conds)}` | {auc:.2f} | "
                  f"{g} ({share:.2f}) | {', '.join(what) or '-'} ({eta:.2f}) | {cv:.2f} | {'yes' if explained else 'no'} |")
        lines.append((name, src_of(role, conds), auc))
    (fdir / "featmap.json").write_text(json.dumps(res, indent=1))
    (fdir / "FEATMAP.md").write_text("\n".join(md) + "\n")
    sem = Path(a.out_semantics) if a.out_semantics else run / "semantics" / "features.py"
    sem.parent.mkdir(parents=True, exist_ok=True)
    body = ["from pdec.mix import lego_concepts as LC", "", f'SAE = "{a.sae}"', "FEATURES = {"]
    body += [f'    "{n}": {s},' for n, s, auc in lines if auc >= a.bar]
    body.append("}")
    sem.write_text("\n".join(body) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
