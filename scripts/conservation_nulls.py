import argparse
import json
import re
from math import comb
from pathlib import Path

import numpy as np


def src(s):
    m = re.match(r"^mlp-(\d+)$", s)
    if m:
        return ("mlp", int(m.group(1)))
    m = re.match(r"^attn_output-(\d+)-(\d+)(?:-|$)", s)
    if m:
        return ("head", f"L{m.group(1)}H{m.group(2)}")
    return ({"wte": "token", "bias": "bias"}.get(s, s), None)


def load_graph(run):
    d = json.loads((Path(run) / "stage3.json").read_text())
    cfg, full = d["config_pruned"], d["config_full"]
    L = len([k for k in cfg if k != "lm_head"])
    H = len(full["0"]["v"])
    heads = {}
    for l in range(L):
        for h in range(H):
            v = cfg[str(l)]["v"].get(str(h), [])
            if v:
                heads[f"L{l}H{h}"] = [(src(q), src(k), p) for q, k, p in cfg[str(l)]["qk"].get(str(h), [])]
    return heads, L, H


def layer(h):
    return int(h[1:].split("H")[0])


def is_bias(x):
    return x[0] == "bias"


def has_bias_mlp(terms, min_layer=0):
    return any(is_bias(q) and k[0] == "mlp" and k[1] >= min_layer for q, k, _ in terms)


def query_free(terms):
    return all(is_bias(q) for q, k, _ in terms)


def hyper_pmf(N, K, n):
    return np.array([comb(K, x) * comb(N - K, n - x) / comb(N, n) for x in range(n + 1)])


def conv_all(pmfs):
    out = np.array([1.0])
    for p in pmfs:
        out = np.convolve(out, p)
    return out


def tail(pmf, k):
    return float(pmf[k:].sum())


def poibin(ps):
    return conv_all([np.array([1 - p, p]) for p in ps])


PPT_ARMS = ["c4_only", "shuff_dyck500_c4", "rand500_c4", "r_sd500_mlp", "r_sd500_blocks"]
PPT_SEEDS = ["0", "1", "2"]


def _resolve_ppt_run(task_dir: Path, step: int) -> Path | None:
    timeline = task_dir / "timeline.json"
    folder = task_dir / f"step{step}"
    if timeline.exists():
        for row in json.loads(timeline.read_text()):
            if row["step"] == step and row.get("run"):
                run = Path(row["run"])
                return run if run.exists() else folder / run.name
        return None
    candidates = list(folder.glob("*/stage3.json"))
    if len(candidates) > 1:
        raise ValueError(f"Multiple runs in {folder}. Select one with pdec.collect.")
    return candidates[0].parent if candidates else None


def ppt_runs(root, seeds=PPT_SEEDS):
    root = Path(root)
    agree = {(a, s): _resolve_ppt_run(root / f"decomp_release_s{s}" / a / "sva_all", 1000)
             for a in PPT_ARMS for s in seeds}
    dyck = {s: _resolve_ppt_run(root / f"decomp_release_s{s}" / "shuff_dyck500" / "dyck_shuffle", 500)
            for s in seeds}
    return agree, dyck


def sal_subject_pairs(heads, strict):
    sal = {h for h, t in heads.items() if has_bias_mlp(t) and (query_free(t) or not strict)}
    pairs = set()
    for g, t in heads.items():
        for q, k, _ in t:
            if k[0] == "head" and k[1] in sal:
                pairs.add((k[1], g))
    return sal, pairs


def part_a(root, seeds=PPT_SEEDS):
    agree, dyck = ppt_runs(root, seeds)
    out = {"per_program": {}, "pooled": {}}
    pooled = {a: {"obs": 0, "pmfs": [], "role_obs": 0, "role_ps": [], "roles": []} for a in PPT_ARMS}
    for s in seeds:
        if dyck[s] is None or not (dyck[s] / "stage3.json").exists():
            continue
        D, L, H = load_graph(dyck[s])
        D = set(D)
        Dl = np.bincount([layer(h) for h in D], minlength=L)
        for a in PPT_ARMS:
            if agree[(a, s)] is None or not (agree[(a, s)] / "stage3.json").exists():
                continue
            heads, _, _ = load_graph(agree[(a, s)])
            A = set(heads)
            cnt = np.bincount([layer(h) for h in A], minlength=L)
            obs = len(A & D)
            pmf = conv_all([hyper_pmf(H, int(Dl[l]), int(cnt[l])) for l in range(L)])
            pmf_flat = hyper_pmf(L * H, len(D), len(A))
            _, pairs = sal_subject_pairs(heads, strict=False)
            roles = sorted({x for p in pairs for x in p})
            r_obs = sum(h in D for h in roles)
            r_ps = [Dl[layer(h)] / H for h in roles]
            out["per_program"][f"{a}/s{s}"] = {
                "n_agree_heads": len(A), "n_dyck_heads": len(D), "overlap": obs,
                "null_mean_layer": float((np.arange(len(pmf)) * pmf).sum()), "p_layer": tail(pmf, obs),
                "null_mean_flat": float((np.arange(len(pmf_flat)) * pmf_flat).sum()), "p_flat": tail(pmf_flat, obs),
                "sal_subj_pairs": sorted(pairs), "role_heads": roles,
                "role_in_dyck": [h for h in roles if h in D], "role_null_mean": float(sum(r_ps)),
                "p_role": tail(poibin(r_ps), r_obs)}
            P = pooled[a]
            P["obs"] += obs
            P["pmfs"].append(pmf)
            P["role_obs"] += r_obs
            P["role_ps"] += r_ps
            P["roles"].append(len(roles))
    for a, P in pooled.items():
        pmf = conv_all(P["pmfs"])
        rp = poibin(P["role_ps"])
        out["pooled"][a] = {"overlap": P["obs"], "null_mean": float((np.arange(len(pmf)) * pmf).sum()),
                            "p_layer": tail(pmf, P["obs"]), "role_heads": int(sum(P["roles"])),
                            "role_in_dyck": P["role_obs"], "role_null_mean": float(sum(P["role_ps"])),
                            "p_role": tail(rp, P["role_obs"])}
    return out


def motif_stats(graphs):
    r = {"programs": len(graphs), "heads": 0, "sal_loose": 0, "sal_strict": 0, "key_reads_head": 0,
         "key_reads_sal_loose": 0, "key_reads_sal_strict": 0, "progs_with_motif_loose": 0,
         "progs_with_motif_strict": 0, "key_edge_null_loose": 0.0, "key_edge_null_strict": 0.0, "key_edges": 0,
         "key_edges_to_sal_loose": 0, "key_edges_to_sal_strict": 0}
    for heads in graphs:
        sl, pl = sal_subject_pairs(heads, strict=False)
        ss, ps = sal_subject_pairs(heads, strict=True)
        r["heads"] += len(heads)
        r["sal_loose"] += len(sl)
        r["sal_strict"] += len(ss)
        r["progs_with_motif_loose"] += bool(pl)
        r["progs_with_motif_strict"] += bool(ps)
        for g, t in heads.items():
            srcs = {k[1] for q, k, _ in t if k[0] == "head" and k[1] in heads}
            if srcs:
                r["key_reads_head"] += 1
                r["key_reads_sal_loose"] += bool(srcs & sl)
                r["key_reads_sal_strict"] += bool(srcs & ss)
            earlier = [h for h in heads if layer(h) < layer(g)]
            for x in srcs:
                r["key_edges"] += 1
                r["key_edges_to_sal_loose"] += x in sl
                r["key_edges_to_sal_strict"] += x in ss
                if earlier:
                    r["key_edge_null_loose"] += sum(h in sl for h in earlier) / len(earlier)
                    r["key_edge_null_strict"] += sum(h in ss for h in earlier) / len(earlier)
    return r


def part_b1(ppt_root, pythia_graphs_160m, seeds=PPT_SEEDS):
    agree, dyck = ppt_runs(ppt_root, seeds)
    out = {}
    agree_ok = [p for p in agree.values() if p is not None and (p / "stage3.json").exists()]
    dyck_ok = [p for p in dyck.values() if p is not None and (p / "stage3.json").exists()]
    out["agreement_all"] = motif_stats([load_graph(p)[0] for p in agree_ok])
    for a in PPT_ARMS:
        ps = [agree[(a, s)] for s in seeds if agree[(a, s)] is not None and (agree[(a, s)] / "stage3.json").exists()]
        out[f"agreement_{a}"] = motif_stats([load_graph(p)[0] for p in ps])
    out["dyck"] = motif_stats([load_graph(p)[0] for p in dyck_ok])
    out["pythia160m_all_tasks"] = motif_stats(list(pythia_graphs_160m.values()))
    return out


def part_b2(lego_root, lego_seeds=("s0", "s1", "s2")):
    root = Path(lego_root)
    allowed = {s if s.startswith("s") else f"s{s}" for s in lego_seeds} if lego_seeds else None
    tls = sorted(root.glob("runs_mix/lego_k5_L6_all30/*/s*/prune/timeline.json"))
    base = root
    if not tls:
        tls = sorted(root.glob("*/s*/prune/timeline.json"))
    rows = []
    for tl in tls:
        seed_name = tl.parent.parent.name
        if allowed is not None and seed_name not in allowed:
            continue
        for row in json.loads(tl.read_text()):
            run = Path(row["run"])
            if not run.is_absolute():
                run = base / run
                if not run.exists():
                    run = tl.parent / Path(row["run"]).relative_to(Path(row["run"]).parents[1])
            if not (run / "stage3.json").exists() or not (run / "rolemap_graph.json").exists():
                continue
            heads, L, H = load_graph(run)
            rm = json.loads((run / "rolemap_graph.json").read_text())
            R = {h for h in heads if rm[h].get("arg", {}).get("own.lhs", 0) >= 0.5}
            Q = {h for h in heads if rm[h].get("qval", {}).get("q.qvar", 0) >= 0.5}
            own = {h: np.mean([rm[h].get(f"qval@d{k}", {}).get("hop0.arg", 0) for k in range(1, 5)]) for h in heads}
            ownmod = {h: np.mean([rm[h].get(f"qval@d{k}", {}).get("hop0.mod", 0) for k in range(1, 5)]) for h in heads}
            for h, t in heads.items():
                qr = any(q[0] == "head" and k[0] == "head" and q[1] in Q and k[1] in R for q, k, _ in t)
                hh = any(q[0] == "head" and k[0] == "head" for q, k, _ in t)
                rows.append({"run": row["run"], "step": row["step"], "meets": row.get("meets_threshold"),
                             "head": h, "layer": layer(h), "qr": qr, "hxh": hh, "own": float(own[h]),
                             "ownmod": float(ownmod[h]), "nQ": len(Q), "nR": len(R)})
    out = {"n_programs": len({r["run"] for r in rows}), "n_head_instances": len(rows)}

    def rate(sel, key):
        s = [r for r in rows if sel(r)]
        return {"n": len(s), "k": sum(r[key] for r in s), "rate": sum(r[key] for r in s) / max(len(s), 1)}

    for key in ("qr", "hxh"):
        out[key] = {
            "all_heads": rate(lambda r: True, key),
            "layer>=2": rate(lambda r: r["layer"] >= 2, key),
            "L3": rate(lambda r: r["layer"] == 3, key),
            "layer>=2_not_L3": rate(lambda r: r["layer"] >= 2 and r["layer"] != 3, key),
            "O_heads(own>=0.3 or ownmod>=0.3)": rate(lambda r: max(r["own"], r["ownmod"]) >= 0.3, key),
            "non_O_heads_layer>=2": rate(lambda r: r["layer"] >= 2 and max(r["own"], r["ownmod"]) < 0.3, key),
            "programs_meeting_bar": rate(lambda r: r["meets"], key),
        }
    progs = {}
    for r in rows:
        p = progs.setdefault(r["run"], {"form_any": False, "form_on_O": False, "has_O": False, "n_heads_l2": 0,
                                         "n_form": 0})
        o = max(r["own"], r["ownmod"]) >= 0.3
        p["has_O"] |= o
        p["form_any"] |= r["qr"]
        p["form_on_O"] |= r["qr"] and o
        p["n_heads_l2"] += r["layer"] >= 2
        p["n_form"] += r["qr"]
    out["programs"] = {"n": len(progs), "with_form": sum(p["form_any"] for p in progs.values()),
                       "with_O": sum(p["has_O"] for p in progs.values()),
                       "with_form_on_O": sum(p["form_on_O"] for p in progs.values())}
    ps, obs = [], 0
    for run, p in progs.items():
        if p["has_O"]:
            ps.append(p["n_form"] / max(p["n_heads_l2"], 1))
            obs += p["form_on_O"]
    out["O_head_has_form"] = {"obs": obs, "n_programs_with_O": len(ps), "null_mean": float(sum(ps)),
                              "p": tail(poibin(ps), obs), "note": "null: the O head replaced by a random layer>=2 graph head of the same program"}
    out["rows"] = rows
    return out


SIZES = ["160m", "410m", "1b"]
REFERENCE = json.loads((Path(__file__).resolve().parents[1] / "configs/pythia_step143000.json").read_text())
CLAIMS = {
    name: {size: (task, REFERENCE["roles"][claim["role"]][size][0]) for size, task in claim["tasks"].items()}
    for name, claim in REFERENCE["claim_tasks"].items()
}
DETNOUN = "determiner_noun"


def pythia_graphs(root):
    root = Path(root)
    out = {}
    for size in SIZES:
        g = {}
        for tdir in sorted((root / f"pythia-{size}").iterdir()):
            if not tdir.is_dir() or tdir.name.startswith("_"):
                continue
            run = None
            tl = tdir / "timeline.json"
            if tl.exists():
                rows = [r for r in json.loads(tl.read_text()) if r["step"] == 143000]
                if rows:
                    rp = Path(rows[0]["run"])
                    if rp.exists():
                        run = rp
                    else:
                        try:
                            run = root / rp.relative_to("runs")
                        except ValueError:
                            run = tdir / rp.parent.name / rp.name
            if run is None:
                ex = [p.parent for p in (tdir / "step143000").glob("*/extract")]
                run = ex[0] if len(ex) == 1 else None
            if run is not None and (run / "stage3.json").exists():
                heads, L, H = load_graph(run)
                g[tdir.name] = (heads, L, H)
        out[size] = g
    return out


def part_b3(root, wins=(0.1, 0.15, 1.0)):
    G = pythia_graphs(root)
    shared = sorted(set.intersection(*[set(G[s]) for s in SIZES]))
    out = {"tasks": {s: sorted(G[s]) for s in SIZES}, "shared_tasks": shared}

    def forms(t):
        return {"any": has_bias_mlp(t, 1), "strict": has_bias_mlp(t, 1) and query_free(t)}

    def frac(xs, k):
        return [int(sum(x[k] for x in xs)), len(xs)]

    headlvl = {}
    for size in SIZES:
        hl = {}
        for tk in shared:
            hs, L, H = G[size][tk]
            for h, t in hs.items():
                f = forms(t)
                r = hl.setdefault(h, {"depth": layer(h) / (L - 1), "n_prog": 0, "any": 0, "strict": 0})
                r["n_prog"] += 1
                r["any"] += f["any"]
                r["strict"] += f["strict"]
        headlvl[size] = hl
    for claim, spec in CLAIMS.items():
        c = {}
        for size in SIZES:
            task, head = spec[size]
            heads, L, H = G[size][task]
            d = layer(head) / (L - 1)
            inst = {tk: forms(G[size][tk][0][head]) for tk in shared if head in G[size][tk][0]}
            same = [forms(t) for h, t in heads.items() if h != head]
            other = [forms(t) for tk in shared if tk != task for h, t in G[size][tk][0].items()]
            detn = [forms(t) for tk in shared if DETNOUN in tk for h, t in G[size][tk][0].items()]
            c[size] = {"task": task, "head": head, "depth": round(d, 3), "observed": forms(heads[head]),
                       "claimed_head_in_programs": {k: f"{int(v['any'])}{int(v['strict'])}" for k, v in inst.items()},
                       "claimed_head_rate_any": frac(list(inst.values()), "any")}
            for k in ("any", "strict"):
                c[size][f"same_program_{k}"] = frac(same, k)
                c[size][f"other_tasks_{k}"] = frac(other, k)
                c[size][f"detnoun_{k}"] = frac(detn, k)
                for w in wins:
                    pool = [r for h, r in headlvl[size].items() if abs(r["depth"] - d) <= w and h != head]
                    c[size][f"headlevel_win{w}_{k}"] = [sum(r[k] > 0 for r in pool), len(pool)]
                    inst_pool = [forms(t) for tk in shared for h, t in G[size][tk][0].items()
                                 if abs(layer(h) / (G[size][tk][1] - 1) - d) <= w and h != head]
                    c[size][f"instance_win{w}_{k}"] = frac(inst_pool, k)
        for k in ("any", "strict"):
            c[f"observed_all3_{k}"] = all(c[s]["observed"][k] for s in SIZES)
            for w in wins:
                for lvl in ("headlevel", "instance"):
                    rates = [c[s][f"{lvl}_win{w}_{k}"][0] / max(c[s][f"{lvl}_win{w}_{k}"][1], 1) for s in SIZES]
                    c[f"P_all3_{lvl}_win{w}_{k}"] = [round(x, 3) for x in rates] + [float(np.prod(rates))]
        out[claim] = c
    base = {}
    for size in SIZES:
        fam = {}
        for tk, (hs, L, H) in G[size].items():
            name = "sva_all" if tk == "sva_all" else "detnoun" if DETNOUN in tk else "anaphor" if "anaphor" in tk \
                else "blimp_sva" if ("subject_verb" in tk or "distractor" in tk) else "other_blimp"
            for t in hs.values():
                f = forms(t)
                x = fam.setdefault(name, [0, 0, 0])
                x[0] += f["any"]
                x[1] += f["strict"]
                x[2] += 1
        base[size] = {k: {"any": v[0], "strict": v[1], "n": v[2]} for k, v in fam.items()}
        hl = headlvl[size]
        base[size]["unique_heads_shared_tasks"] = {"n": len(hl), "any_in_>=1_prog": sum(r["any"] > 0 for r in hl.values()),
                                                   "strict_in_>=1_prog": sum(r["strict"] > 0 for r in hl.values())}
    out["base_rates"] = base
    return out, G


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppt", required=True)
    ap.add_argument("--pythia", required=True)
    ap.add_argument("--lego", required=True)
    ap.add_argument("--ppt_seeds", default=",".join(PPT_SEEDS), help="comma-separated PPT seeds (default: 0,1,2)")
    ap.add_argument("--lego_seeds", default="s0,s1,s2", help="comma-separated LEGO seeds (default: s0,s1,s2; pass '' for all)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ppt_seeds = [s.strip() for s in a.ppt_seeds.split(",") if s.strip()]
    lego_seeds = [s.strip() for s in a.lego_seeds.split(",") if s.strip()]
    res = {"A_ppt_head_reuse": part_a(a.ppt, ppt_seeds)}
    b3, G = part_b3(a.pythia)
    res["B1_ppt_salience_motif"] = part_b1(a.ppt, {t: v[0] for t, v in G["160m"].items()}, ppt_seeds)
    res["B2_lego_lookup"] = part_b2(a.lego, lego_seeds)
    res["B3_pythia_content_key"] = b3
    rows = res["B2_lego_lookup"].pop("rows")
    print(json.dumps(res, indent=1, default=str))
    if a.out:
        res["B2_lego_lookup"]["rows"] = rows
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
