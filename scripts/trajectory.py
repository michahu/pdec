import argparse
import json
import os
import shlex
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path("runs/trajectory")
SCANS = {
    "sva": ("sva_simple,sva_nounpp,sva_rc,sva_within_rc", "six"),
    "anaphor": ("blimp_anaphor_number_agreement,blimp_anaphor_gender_agreement", "six"),
    "blimp_sva": ("blimp_regular_plural_subject_verb_agreement_1,blimp_irregular_plural_subject_verb_agreement_1,"
                  "blimp_distractor_agreement_relational_noun", "six"),
    "blimp_detnoun": ("blimp_determiner_noun_agreement_1,blimp_determiner_noun_agreement_irregular_1,"
                      "blimp_determiner_noun_agreement_with_adjective_1", "six"),
    "person": ("sva_simple,sva_nounpp,sva_rc,sva_within_rc,blimp_anaphor_number_agreement,blimp_anaphor_gender_agreement,"
               "blimp_regular_plural_subject_verb_agreement_1,blimp_irregular_plural_subject_verb_agreement_1,"
               "blimp_distractor_agreement_relational_noun", "person"),
}
SCAN_CONCEPTS = {
    "six": "attend_latest_subject,attend_main_subject,attend_clause_subject,prev_token,attend_nouns,attend_recent_noun",
    "person": "attend_latest_subject,attend_latest_person,attend_main_subject,attend_clause_subject",
}
TASKS = ["sva_simple", "sva_nounpp", "sva_rc", "sva_within_rc", "blimp_anaphor_number_agreement",
         "blimp_anaphor_gender_agreement", "blimp_regular_plural_subject_verb_agreement_1",
         "blimp_irregular_plural_subject_verb_agreement_1", "blimp_distractor_agreement_relational_noun",
         "blimp_determiner_noun_agreement_1", "blimp_determiner_noun_agreement_irregular_1",
         "blimp_determiner_noun_agreement_with_adjective_1"]
CONCEPTS = ["prev_token", "attend_clause_subject", "attend_latest_subject", "attend_latest_person", "attend_main_subject"]
SCAN_OF = {"attend_latest_person": ["person"]}
FEATURE_TASKS = ["blimp_anaphor_number_agreement", "blimp_anaphor_gender_agreement", "sva_all",
                 "blimp_irregular_plural_subject_verb_agreement_1", "blimp_regular_plural_subject_verb_agreement_1",
                 "blimp_distractor_agreement_relational_noun", "blimp_determiner_noun_agreement_1",
                 "blimp_determiner_noun_agreement_irregular_1", "blimp_determiner_noun_agreement_with_adjective_1"]
LABEL_PREDICATES = ("plural_noun,singular_noun,person_noun,irregular_plural_noun,referent_gender:gender=female,"
                    "referent_gender:gender=male,determiner_number:number=plural,determiner_number:number=singular")
SCAN_PREDICATES = ("plural_noun,singular_noun,irregular_plural_noun,person_noun,person_noun:token=first,"
                   "referent_gender:gender=female,referent_gender:gender=male,determiner_number:number=plural,"
                   "determiner_number:number=singular")
SCAN_FEATURE_TASKS = ("sva_all,blimp_anaphor_gender_agreement,blimp_anaphor_number_agreement,"
                      "blimp_irregular_plural_subject_verb_agreement_1,blimp_determiner_noun_agreement_irregular_1,"
                      "blimp_determiner_noun_agreement_1")
FAMILIES = {
    "plural": ("plural_noun", (0.0, 0.25), "plural_noun",
               "blimp_anaphor_number_agreement,sva_all,blimp_regular_plural_subject_verb_agreement_1"),
    "lateplural_ctrl": ("plural_noun", (0.5, 1.0), "controller_number:number=plural",
                        "blimp_irregular_plural_subject_verb_agreement_1,sva_all,blimp_regular_plural_subject_verb_agreement_1"),
    "female": ("referent_gender:gender=female", (0.0, 1.0), "referent_gender:gender=female", "blimp_anaphor_gender_agreement"),
    "det": ("determiner_number:number=*", (0.0, 1.0), None,
            "blimp_determiner_noun_agreement_1,blimp_determiner_noun_agreement_irregular_1,"
            "blimp_determiner_noun_agreement_with_adjective_1"),
}
N_LAYERS = {"pythia-160m": 12, "pythia-410m": 24, "pythia-1b": 16}


def rundir(model, rev):
    return ROOT / model / rev


def reference_heads(model):
    spec = json.loads((Path(__file__).resolve().parents[1] / "configs/pythia_step143000.json").read_text())
    size = model.removeprefix("pythia-")
    roles = spec["roles"]
    person = roles["person"][size] + spec["trajectory_extra"][size]
    return {"prev_token": roles["prev"][size], "attend_clause_subject": roles["controller"][size],
            "attend_main_subject": roles["diffuse"][size], "attend_latest_subject": person,
            "attend_latest_person": person}


def heads(model, rev, top=2):
    reference = reference_heads(model)
    d = rundir(model, rev)
    cands = defaultdict(list)
    for c in CONCEPTS:
        for name in SCAN_OF.get(c, [k for k, v in SCANS.items() if v[1] == "six"]):
            f = d / "scan" / f"{name}.json"
            sm = json.loads(f.read_text())["summary"].get(c) if f.exists() else None
            if not sm:
                continue
            ranked = sorted(sm["top"], key=lambda r: (not r["consistent"], -r["worst_mass"]))
            cands[c] += [r["head"] for r in ranked[:top]]
        new = [h for h in dict.fromkeys(cands[c]) if h not in reference[c]]
        cands[c] = reference[c] + new[:3]
    sem = d / "semantics"
    sem.mkdir(parents=True, exist_ok=True)
    for c, hs in cands.items():
        (sem / f"{c}.py").write_text(
            "from pdec import concepts as C\n\nROWS = \"scored\"\n"
            f"SELECTORS = {{h: [C.{c}, C.to_bos] for h in {hs!r}}}\n")
    (sem / "candidates.json").write_text(json.dumps(cands, indent=1))
    print(json.dumps(cands))


def binds(model, rev, per_family=4):
    d = rundir(model, rev)
    lab = json.loads((d / "labels_full.json").read_text())
    scan = json.loads((d / "features_scan.json").read_text())["concepts"] if (d / "features_scan.json").exists() else {}
    L = N_LAYERS[model]
    attr = defaultdict(float)
    best = {}
    for r in lab["runs"].values():
        for f in r["features"]:
            attr[f["feature"]] += abs(f["attribution"])
            best[f["feature"]] = f["best_predicate"]
    out = {}
    for fam, (pred, (lo, hi), bound, tasks) in FAMILIES.items():
        def ok(feat):
            l = int(feat.split("/")[0].split("-")[1])
            p = best[feat] or ""
            match = p.startswith(pred[:-1]) if pred.endswith("*") else p == pred
            return match and lo <= l / max(L - 1, 1) <= hi
        def in_range(feat):
            return lo <= int(feat.split("/")[0].split("-")[1]) / max(L - 1, 1) <= hi

        def detector(p):
            top = [r["feature"] for r in scan.get(p, {}).get("top", []) if in_range(r["feature"])]
            return top[:1]

        picked = sorted((f for f in attr if ok(f)), key=lambda f: -attr[f])
        if fam == "det":
            spec = []
            for p in ("determiner_number:number=plural", "determiner_number:number=singular"):
                fs = [g for g in picked if best[g] == p][:per_family // 2]
                spec += [f"{f}={p}" for f in dict.fromkeys(fs + detector(p))]
        else:
            fs = picked[:per_family] + detector(pred)
            spec = [f"{f}={bound}" for f in dict.fromkeys(fs)]
        out[fam] = {"tasks": tasks, "binds": spec,
                    "attribution": {s.split("=")[0]: attr.get(s.split("=")[0], 0.0) for s in spec}}
    (d / "binds.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v["binds"] for k, v in out.items()}))


PRE = 'source .venv/bin/activate; export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" PYTHONPATH=. OMP_NUM_THREADS=16; '


def sbatch(args, wrap=None, dry=False):
    cmd = ["sbatch", "--parsable"] + args + (["--wrap", PRE + wrap] if wrap else [])
    if dry:
        print(" ".join(shlex.quote(c) for c in cmd))
        return "DRY"
    return subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().split(";")[0]


def submit(models, revs, cpu_account, dry):
    Path("logs").mkdir(exist_ok=True)
    jobs = []
    hf_home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    acct = ["--account", cpu_account] if cpu_account else []
    for m in models:
        mem = "128G" if m == "pythia-1b" else "96G"
        cpu = acct + ["--cpus-per-task=16", f"--mem={mem}", "--output=logs/%x-%A_%a.out"]
        tag = m.replace("pythia-", "")
        jdl = sbatch(acct + ["--cpus-per-task=4", f"--mem={mem}", "--output=logs/%x-%j.out",
                      f"--job-name=tj-dl-{tag}", "--time=4:00:00"],
                     "python -c \"import sys; from transformers import AutoModelForCausalLM, AutoTokenizer; "
                     f"[(AutoModelForCausalLM.from_pretrained('EleutherAI/{m}', revision=r), "
                     f"AutoTokenizer.from_pretrained('EleutherAI/{m}', revision=r), print('ok', r, flush=True)) "
                     f"for r in {list(revs)!r}]\"", dry)
        for rev in revs:
            d = rundir(m, rev)
            short = f"{tag}-{rev.replace('step', 's')}"
            scans = " && ".join(
                f"python scripts/concept_scan.py --device cpu --model EleutherAI/{m} --revision {rev} --concepts "
                f"{SCAN_CONCEPTS[c]} --n_batches 12 --tasks {t} --out {d}/scan/{name}.json"
                for name, (t, c) in SCANS.items())
            ja = sbatch(cpu + [f"--job-name=tj-scan-{short}", "--time=4:00:00", f"--dependency=afterok:{jdl}"],
                        f"mkdir -p {d}/scan; {scans} && python scripts/trajectory.py heads --model {m} --revision {rev}", dry)
            T = " ".join(TASKS)
            C = " ".join(CONCEPTS)
            jc = sbatch(cpu + [f"--job-name=tj-cons-{short}", "--time=8:00:00", f"--array=0-{len(TASKS) - 1}",
                               f"--dependency=afterok:{ja}"],
                        f"T=({T}); t=${{T[$SLURM_ARRAY_TASK_ID]}}; mkdir -p {d}/consistency; for c in {C}; do "
                        f"python scripts/consistency.py --device cpu --model EleutherAI/{m} --revision {rev} "
                        f"--semantics {d}/semantics/$c.py --tasks $t --graphs full --out {d}/consistency/${{c}}__$t.json "
                        f"|| echo FAILED $c $t; done", dry)
            sae_time = {"pythia-160m": "3:00:00", "pythia-410m": "6:00:00", "pythia-1b": "12:00:00"}[m]
            jb = sbatch([f"--job-name=tj-sae-{short}", f"--time={sae_time}", "--array=0", f"--dependency=afterok:{jdl}",
                         f"--export=ALL,MODEL=EleutherAI/{m},REV={rev},KS=32,HF_HOME={hf_home}",
                         "scripts/slurm/sae.sbatch"], None, dry)
            sae = f"sae/{m}/{rev}/k32"
            FT = " ".join(FEATURE_TASKS)
            bs = "--batch_size 8 --n_batches 16" if m == "pythia-1b" else "--batch_size 16 --n_batches 8"
            jd = sbatch(cpu + [f"--job-name=tj-feat-{short}", "--time=8:00:00", f"--array=0-{len(FEATURE_TASKS)}",
                               f"--dependency=afterok:{jb}"],
                        f"T=({FT}); i=$SLURM_ARRAY_TASK_ID; if [ $i = {len(FEATURE_TASKS)} ]; then "
                        f"python scripts/feature_scan.py --device cpu --model EleutherAI/{m} --revision {rev} --sae {sae} "
                        f"--concepts {SCAN_PREDICATES} --tasks {SCAN_FEATURE_TASKS} --out {d}/features_scan.json; else "
                        f"python -m pdec.sae features --device cpu --model EleutherAI/{m} --revision {rev} --task ${{T[$i]}} "
                        f"--sae {sae} {bs} --corpus_batches 8 --out {d}/mlp_full/${{T[$i]}}; fi", dry)
            causal = " ; ".join(
                f"B=$(python -c \"import json; print(' '.join('--bind ' + b for b in json.load(open('{d}/binds.json'))"
                f"['{fam}']['binds']))\"); [ -n \"$B\" ] && python scripts/feature_causal.py --device cpu "
                f"--model EleutherAI/{m} --revision {rev} --sae {sae} $B --tasks {FAMILIES[fam][3]} --batch_size 16 "
                f"--out {d}/feature_causal_{fam}.json || echo FAILED {fam}"
                for fam in FAMILIES)
            je = sbatch(cpu + [f"--job-name=tj-fcausal-{short}", "--time=8:00:00", f"--dependency=afterany:{jd}"],
                        f"python scripts/label_features.py --device cpu {d}/mlp_full/*/features.json --predicates "
                        f"{LABEL_PREDICATES} --top 12 --out {d}/labels_full.json && "
                        f"python scripts/trajectory.py binds --model {m} --revision {rev} && {{ {causal} ; }}", dry)
            jobs.append({"model": m, "revision": rev, "download": jdl, "scan": ja, "consistency": jc, "sae": jb, "features": jd,
                         "feature_causal": je})
            print(m, rev, ja, jc, jb, jd, je, flush=True)
    if not dry:
        ROOT.mkdir(parents=True, exist_ok=True)
        log = ROOT / "jobs.json"
        old = json.loads(log.read_text()) if log.exists() else []
        log.write_text(json.dumps(old + jobs, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["heads", "binds", "submit"])
    ap.add_argument("--model")
    ap.add_argument("--revision")
    ap.add_argument("--models", nargs="+", default=["pythia-160m", "pythia-410m", "pythia-1b"])
    ap.add_argument("--revisions", nargs="+",
                    default=["step4", "step16", "step64", "step256", "step1000", "step4000", "step16000", "step64000"])
    ap.add_argument("--cpu_account", default=os.environ.get("SLURM_ACCOUNT", ""),
                    help="optional SLURM --account for CPU jobs")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if a.cmd == "heads":
        heads(a.model, a.revision)
    elif a.cmd == "binds":
        binds(a.model, a.revision)
    else:
        submit(a.models, a.revisions, a.cpu_account, a.dry_run)


if __name__ == "__main__":
    main()
