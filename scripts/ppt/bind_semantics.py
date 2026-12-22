import argparse
import json
from pathlib import Path

TASKS = "sva_simple,sva_nounpp,sva_rc,sva_within_rc"
CONCEPTS = ["prev_token", "attend_clause_subject", "attend_latest_subject", "attend_main_subject"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decomp", required=True)
    ap.add_argument("--scan", required=True, help="concept_scan/<recipe> directory")
    ap.add_argument("--seed", required=True)
    ap.add_argument("--task", default="sva_all")
    ap.add_argument("--step", type=int, default=1000)
    ap.add_argument("--local_root", default=None, help="prefix of the local copy to replace (default: parent of --decomp)")
    ap.add_argument("--remote_root", default=None)
    a = ap.parse_args()
    local_root = str(Path(a.local_root or Path(a.decomp).parent))
    for tl in sorted(Path(a.decomp).glob(f"*/{a.task}/timeline.json")):
        arm = tl.parent.parent.name
        row = next(r for r in json.loads(tl.read_text()) if r["step"] == a.step)
        run = Path(row["run"])
        summ = json.loads((Path(a.scan) / arm / f"s{a.seed}" / f"step{a.step}.json").read_text())["summary"]
        best = {}
        for c in CONCEPTS:
            for t in summ[c]["top"]:
                if t["consistent"] and t["mean_mass"] > best.get(t["head"], ("", -1))[1]:
                    best[t["head"]] = (c, t["mean_mass"])
        sel = {h: best.get(h, ("attend_nouns", None)) for h in row["heads"]}
        lines = ["from pdec import concepts as C", "", 'ROWS = "scored"', "SELECTORS = {"]
        lines += [f'    "{h}": [C.{c}, C.to_bos],' for h, (c, _) in sel.items()]
        lines += ["}", ""]
        (run / "semantics").mkdir(exist_ok=True)
        (run / "semantics" / "scan_bound.py").write_text("\n".join(lines))
        r = str(run)
        if a.remote_root:
            r = r.replace(local_root, a.remote_root, 1)
        print(f"python scripts/consistency.py --run {r} --semantics {r}/semantics/scan_bound.py --tasks {TASKS} "
              f"--graphs run,full --device cpu --out {r}/semantics/consistency_scan_bound.json "
              f"> {r}/semantics/consistency_scan_bound.stdout.txt 2>&1")


if __name__ == "__main__":
    main()
