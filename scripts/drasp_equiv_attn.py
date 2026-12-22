import argparse
import glob
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from pdec import concepts as C
from pdec.harness import Context, load_graph
from pdec.model_utils import layer_types, load_model
from pdec.tasks import make_task

SIZES = ["160m", "410m", "1b"]
OLMICRO_SIZES = ["275m", "450m", "810m", "1.4b", "2.7b"]
ROLES = json.loads((Path(__file__).resolve().parents[1] / "configs/pythia_step143000.json").read_text())["roles"]
CONCEPT = {"prev": "prev_token", "person": "attend_latest_person", "diffuse": "attend_main_subject",
           "controller": "attend_clause_subject"}
TASKS = ["sva_all", "blimp_anaphor_number_agreement", "blimp_anaphor_gender_agreement",
         "blimp_regular_plural_subject_verb_agreement_1", "blimp_irregular_plural_subject_verb_agreement_1",
         "blimp_distractor_agreement_relational_noun", "blimp_determiner_noun_agreement_1",
         "blimp_determiner_noun_agreement_irregular_1", "blimp_determiner_noun_agreement_with_adjective_1"]
ROLE_HEADS = {s: {h for r in ROLES.values() for h in r.get(s, [])} for s in SIZES}


def pl(hd):
    l, h = hd[1:].split("H")
    return int(l), int(h)


def selected_run(runs_root, size, task, family="pythia", revision=None):
    if family == "olmicro":
        rev = revision or "main"
        ex = glob.glob(f"{runs_root}/olmicro-{size}-base/{task}/{rev}/*/extract/program_drasp.py")
        return str(Path(ex[0]).parent.parent) if len(ex) == 1 else None
    if size == "160m":
        tl = Path(f"{runs_root}/pythia-160m/{task}/timeline.json")
        if not tl.exists():
            return None
        t = json.loads(tl.read_text())
        return next((x["run"] for x in t if x["step"] == 143000), None)
    rev = revision or "step143000"
    ex = glob.glob(f"{runs_root}/pythia-{size}/{task}/{rev}/*/extract/program_drasp.py")
    if len(ex) != 1:
        return None
    return str(Path(ex[0]).parent.parent)


def _auto_pick_head(attn_s, allheads_s, rows_sc, rows_all, tg):
    has = rows_sc & tg.any(-1)
    if not has.any():
        has = rows_all & tg.any(-1)
    if not has.any():
        return allheads_s[0]
    flat = attn_s.flatten(0, 1)
    mass = (flat * tg[None]).sum(-1)[:, has].mean(-1)
    return allheads_s[int(mass.argmax())]


def kept_heads(run):
    cfg = json.loads((Path(run) / "stage3.json").read_text())["config_pruned"]
    return {f"L{l}H{h}" for l in cfg if l != "lm_head" for h, v in cfg[l]["v"].items() if v}


def row_stats(P, Q, rows, tgt):
    tv = 0.5 * (P - Q).abs().sum(-1)
    Pn, Qn = P[..., 1:], Q[..., 1:]
    sp, sq = Pn.sum(-1), Qn.sum(-1)
    ok = rows & (sp > 0.05) & (sq > 0.05)
    tvn = 0.5 * (Pn / sp.clamp_min(1e-9)[..., None] - Qn / sq.clamp_min(1e-9)[..., None]).abs().sum(-1)
    t1 = P.argmax(-1) == Q.argmax(-1)
    ap, aq = Pn.argmax(-1), Qn.argmax(-1)
    t1n = ap == aq
    has = rows & tgt.any(-1)
    onp = tgt[..., 1:].gather(-1, ap[..., None])[..., 0]
    onq = tgt[..., 1:].gather(-1, aq[..., None])[..., 0]
    f = lambda x, m: float(x[m].float().mean()) if m.any() else float("nan")
    return {"tv": f(tv, rows), "tv_nobos": f(tvn, ok), "top1": f(t1, rows), "top1_nobos": f(t1n, ok),
            "both_on_target": f(onp & onq, has), "a_on_target": f(onp, has), "b_on_target": f(onq, has),
            "a_mass_target": f((P * tgt).sum(-1), has), "b_mass_target": f((Q * tgt).sum(-1), has),
            "n_rows": int(rows.sum()), "n_rows_target": int(has.sum())}


def mean_tv(P, Qs, rows):
    tv = 0.5 * (P[None] - Qs).abs().sum(-1)
    return (tv * rows[None]).sum((1, 2)) / rows.sum()


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.environ.get("PDEC_RUNS", "runs"))
    ap.add_argument("--family", default="pythia", choices=["pythia", "olmicro"],
                    help="model family: pythia (EleutherAI/pythia-*) or olmicro (allenai/olmicro-*-base)")
    ap.add_argument("--revision", default=None,
                    help="checkpoint revision (default: step143000 for pythia, main for olmicro)")
    ap.add_argument("--sizes", default=None,
                    help="comma-separated sizes (default: 160m,410m,1b for pythia; 275m,450m,810m,1.4b,2.7b for olmicro)")
    ap.add_argument("--roles_json", default=None,
                    help="optional JSON overriding/extending ROLES ({role: {size: [head, ...]}})")
    ap.add_argument("--no_graphs", action="store_true",
                    help="skip loading decompiled stage-3 graphs (original models only)")
    ap.add_argument("--n_batches", type=int, default=4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--n_null", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = random.Random(0)
    default_sizes = OLMICRO_SIZES if a.family == "olmicro" else SIZES
    raw_sizes = a.sizes if a.sizes is not None else ",".join(default_sizes)
    sizes = [s.strip().removeprefix("pythia-").removeprefix("olmicro-").removesuffix("-base")
             for s in raw_sizes.split(",") if s.strip()]
    roles_map = ({r: {} for r in CONCEPT} if a.family == "olmicro"
                 else {r: {s: list(hs) for s, hs in d.items()} for r, d in ROLES.items()})
    if a.roles_json:
        for r, d in json.loads(Path(a.roles_json).read_text()).items():
            roles_map.setdefault(r, {}).update(
                {s.removeprefix("pythia-").removeprefix("olmicro-").removesuffix("-base"): list(hs) for s, hs in d.items()}
            )
    rev = a.revision or ("main" if a.family == "olmicro" else "step143000")
    model_id = (lambda s: f"allenai/olmicro-{s}-base") if a.family == "olmicro" else (lambda s: f"EleutherAI/pythia-{s}")
    models = {s: load_model(model_id(s), rev, a.device) for s in sizes}
    tok = next(iter(models.values()))[1]
    dims = {s: (m.config.num_hidden_layers, m.config.num_attention_heads) for s, (m, _) in models.items()}
    lt_map = {s: layer_types(m) for s, (m, _) in models.items()}
    depth = lambda s, hd: pl(hd)[0] / max(dims[s][0] - 1, 1)
    allheads = {s: [f"L{l}H{h}" for l in range(dims[s][0]) for h in range(dims[s][1])] for s in sizes}
    out = {"family": a.family, "revision": rev, "sizes": sizes, "layer_types": lt_map, "roles": {}, "tasks": {}, "runs": {}, "prompts": {}}
    for t in a.tasks.split(","):
        task = make_task(t, tok, seed=4242, heldout=True, n_context=[0, 3], bos=True)
        batches = [task.batch(a.batch_size, "cpu") for _ in range(a.n_batches)]
        T = max(b[0].size(1) for b in batches)
        ids = torch.cat([torch.nn.functional.pad(b[0], (0, T - b[0].size(1)), value=tok.eos_token_id) for b in batches])
        valid = torch.cat([torch.nn.functional.pad(b[2], (0, T - b[2].size(1)), value=False) for b in batches])
        lens = valid.sum(-1)
        N = ids.size(0)
        rows_all = torch.zeros(N, T, dtype=torch.bool)
        rows_sc = torch.zeros(N, T, dtype=torch.bool)
        for n in range(N):
            rows_all[n, 1:int(lens[n]) - 1] = True
            rows_sc[n, int(lens[n]) - 2] = True
        tgts = {}
        for r, c in CONCEPT.items():
            fn = getattr(C, c)
            tg = torch.zeros(N, T, T, dtype=torch.bool)
            for n in range(N):
                L_ = int(lens[n])
                S = np.asarray(fn(Context(ids[n, :L_].tolist(), tok)), dtype=np.float64)
                S = np.where(np.isfinite(S), S, -1.0)
                tg[n, :L_, :L_] = torch.as_tensor(S > 0) & torch.ones(L_, L_, dtype=torch.bool).tril()
            tgts[r] = tg
        out["prompts"][t] = [tok.decode(ids[n, 1:int(lens[n])]) for n in range(min(4, N))]
        A = {}
        for s, (m, _) in models.items():
            att = torch.stack(m(ids.to(a.device), output_attentions=True).attentions).float().cpu()
            A[s] = att.permute(0, 2, 1, 3, 4).contiguous()

        for role, hs in roles_map.items():
            for s in sizes:
                if not hs.get(s):
                    hs[s] = [_auto_pick_head(A[s], allheads[s], rows_sc, rows_all, tgts[role])]
        role_heads = {s: {h for r in roles_map.values() for h in r.get(s, [])} for s in sizes}
        out["roles"] = {r: {s: hs[s] for s in sizes} for r, hs in roles_map.items()}

        def get(s, hd, attn=A):
            return attn[s][pl(hd)]

        G = {}
        if not a.no_graphs:
            for s, (m, _) in models.items():
                run = selected_run(a.runs, s, t, family=a.family, revision=rev)
                if run is None or not (Path(run) / "stage3.json").exists():
                    out["runs"].setdefault(s, {})[t] = {"run": None, "role_heads_kept": []}
                    continue
                keep = kept_heads(run) & role_heads[s]
                out["runs"].setdefault(s, {})[t] = {"run": run, "role_heads_kept": sorted(keep)}
                if not keep:
                    continue
                init_task = make_task(t, tok, seed=1, heldout=True, n_context=[0, 3], bos=True)
                gm, gp, masks_fn, stage = load_graph(run, m, init_task, "run")
                rec = {"_want": {"probs"}}
                gm(ids.to(a.device), masks_fn(N), gp, record=rec)
                for hd in keep:
                    l, h = pl(hd)
                    G[(s, hd)] = rec[("probs", l)][:, h].float().cpu()
                del gm, gp, rec
        res = {}
        for role, hs in roles_map.items():
            tg = tgts[role]
            rr = res.setdefault(role, {"pairs": [], "graph_vs_orig": [], "single": []})
            for s in sizes:
                for hd in hs[s]:
                    for rows, rn in ((rows_all, "all"), (rows_sc, "scored")):
                        P = get(s, hd)
                        has = rows & tg.any(-1)
                        on = tg[..., 1:].gather(-1, P[..., 1:].argmax(-1)[..., None])[..., 0]
                        rr["single"].append({"size": s, "head": hd, "rows": rn, "graph": "orig",
                                             "mass_target": float((P * tg).sum(-1)[has].mean()) if has.any() else None,
                                             "top_nobos_on_target": float(on[has].float().mean()) if has.any() else None,
                                             "mass_bos": float(P[..., 0][rows].mean())})
                        if (s, hd) in G:
                            Pg = G[(s, hd)]
                            st = row_stats(Pg, P, rows, tg)
                            rr["graph_vs_orig"].append({"size": s, "head": hd, "rows": rn, **st})
            for i, sa in enumerate(sizes):
                for sb in sizes[i + 1:]:
                    for ha in hs[sa]:
                        for hb in hs[sb]:
                            pool_a = [x for x in allheads[sa] if abs(depth(sa, x) - depth(sa, ha)) <= 0.10 and x not in role_heads[sa]]
                            pool_b = [x for x in allheads[sb] if abs(depth(sb, x) - depth(sb, hb)) <= 0.10 and x not in role_heads[sb]]
                            for rows, rn in ((rows_all, "all"), (rows_sc, "scored")):
                                Pa, Pb = get(sa, ha), get(sb, hb)
                                rec = {"a": f"{sa}:{ha}", "b": f"{sb}:{hb}", "rows": rn, "graph": "orig",
                                       **row_stats(Pa, Pb, rows, tg)}
                                n1 = [row_stats(Pa, get(sb, x), rows, tg) for x in pool_b]
                                pairs = [(x, y) for x in pool_a for y in pool_b]
                                rng.shuffle(pairs)
                                n2 = [row_stats(get(sa, x), get(sb, y), rows, tg) for x, y in pairs[:a.n_null]]
                                for nm, nl in (("null_rolevsrand", n1), ("null_randpair", n2)):
                                    rec[nm] = {k: float(np.nanmean([d[k] for d in nl])) for k in ("tv", "tv_nobos", "top1", "top1_nobos", "both_on_target")} if nl else None
                                    rec[nm + "_tv_list"] = [round(d["tv"], 4) for d in nl]
                                if rn == "all":
                                    Qb = A[sb].flatten(0, 1)
                                    tvb = mean_tv(Pa, Qb, rows)
                                    rec["rank_b_among_B"] = int((tvb < tvb[allheads[sb].index(hb)]).sum()) + 1
                                    rec["best_B_for_a"] = allheads[sb][int(tvb.argmin())]
                                    Qa = A[sa].flatten(0, 1)
                                    tva = mean_tv(Pb, Qa, rows)
                                    rec["rank_a_among_A"] = int((tva < tva[allheads[sa].index(ha)]).sum()) + 1
                                    rec["best_A_for_b"] = allheads[sa][int(tva.argmin())]
                                    rec["n_heads_A"], rec["n_heads_B"] = len(allheads[sa]), len(allheads[sb])
                                rr["pairs"].append(rec)
                                for ga, gb in (((sa, ha) in G, (sb, hb) in G),):
                                    if ga or gb:
                                        Ga = G.get((sa, ha), Pa)
                                        Gb = G.get((sb, hb), Pb)
                                        rr["pairs"].append({"a": f"{sa}:{ha}", "b": f"{sb}:{hb}", "rows": rn,
                                                            "graph": f"{'graph' if ga else 'orig'}-{'graph' if gb else 'orig'}",
                                                            **row_stats(Ga, Gb, rows, tg)})
        out["tasks"][t] = res
        print(f"{t}: {N} prompts, T={T}, graphs {sorted(G)}", flush=True)
        del A, G
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
