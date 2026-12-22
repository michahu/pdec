import argparse
import glob
import json
from collections import defaultdict

SIZES = ["70m", "160m", "410m", "1b", "1.4b", "2.8b", "6.9b", "12b"]

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--metric", default="pair_match")
ap.add_argument("--revision", default="step143000")
a = ap.parse_args()
rows = defaultdict(dict)
for f in glob.glob(f"{a.root}/*/*/{a.revision}.json"):
    r = json.load(open(f))
    rows[r["task"]][r["model"].split("pythia-")[-1]] = r
Gs = sorted({int(k.split("_G")[1]) for d in rows.values() for r in d.values() for k in r if k.startswith("linear_ln_G")})
print(f"| task | model | orig acc | {a.metric} at G=" + " / ".join(map(str, Gs)) + " | LD recovered at G=" + " / ".join(map(str, Gs)) + " |")
print("|---|---|---|---|---|")
for t in sorted(rows):
    for m in sorted(rows[t], key=lambda m: SIZES.index(m) if m in SIZES else 99):
        r = rows[t][m]
        acc = r["real_ln"].get("orig_pair_acc", r["real_ln"].get("orig_acc_task_tok", float("nan")))
        fid = " / ".join(f"{r.get(f'linear_ln_G{G}', {}).get(a.metric, float('nan')):.2f}" for G in Gs)
        ld = " / ".join(f"{r.get(f'linear_ln_G{G}', {}).get('logit_diff_recovered', float('nan')):.2f}" for G in Gs)
        print(f"| {t} | {m} | {acc:.2f} | {fid} | {ld} |")
