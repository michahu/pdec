import argparse
import json
from pathlib import Path


def key_sources(ir_path):
    statements = json.loads(Path(ir_path).read_text())["statements"]

    def head(s):
        return f"L{s['layer']}H{s['head']}"

    owner = {s["id"]: head(s) for s in statements if s["op"] in ("aggregate", "gdn")}
    edges = {}
    for s in statements:
        if s["op"] == "select":
            keys = [s["k_var"]]
        elif s["op"] == "gdn":
            keys = s["k_vars"]
        else:
            continue
        edges.setdefault(head(s), set()).update(owner[k] for k in keys if k in owner)
    return edges


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--step", type=int, default=1000)
    a = ap.parse_args()
    row = next(r for r in json.loads((Path(a.root) / "timeline.json").read_text()) if r["step"] == a.step)
    run = Path(row["run"])
    graph = json.loads((run / "role_mass.json").read_text())["graph"]
    keys = key_sources(run / "extract" / "ir.json")
    roles = {}
    for h, m in graph.items():
        roles[h] = ("subject" if m["clause_subj"] >= 0.5 else "prev" if m["prev"] >= 0.5 else "other")
    subjects = [h for h in roles if roles[h] == "subject"]
    salience = sorted({s for h in subjects for s in keys.get(h, ()) if roles.get(s) != "subject"})
    for s in salience:
        roles[s] = "salience"
    concept = {"subject": "attend_clause_subject", "prev": "prev_token", "salience": "attend_nouns", "other": "attend_nouns"}
    lines = ["from pdec import concepts as C", "", 'ROWS = "scored"', "SELECTORS = {"]
    for h in sorted(graph, key=lambda x: tuple(map(int, x[1:].split("H")))):
        lines.append(f'    "{h}": [C.{concept[roles[h]]}, C.to_bos],')
    lines += ["}", ""]
    (run / "semantics").mkdir(exist_ok=True)
    (run / "semantics" / "circuit.py").write_text("\n".join(lines))
    (run / "semantics" / "circuit.json").write_text(json.dumps(dict(
        run=str(run), roles=roles, subject=subjects, salience=salience,
        key_edges={h: sorted(v) for h, v in keys.items() if v}, graph_mass=graph), indent=1))
    print(run)


if __name__ == "__main__":
    main()
