#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${PDEC_DATA:-data}"
mkdir -p "$DATA/sva" "$DATA/blimp"
FC=https://raw.githubusercontent.com/saprmarks/feature-circuits/main/data
for subset in simple nounpp rc within_rc; do
  for split in train test; do
    [ -s "$DATA/sva/${subset}_${split}.json" ] || curl -fsSL -o "$DATA/sva/${subset}_${split}.json" "$FC/${subset}_${split}.json"
  done
done
BL=https://raw.githubusercontent.com/alexwarstadt/blimp/master/data
for uid in $(curl -fsSL https://api.github.com/repos/alexwarstadt/blimp/contents/data | python3 -c \
    "import json,sys; print(' '.join(d['name'][:-6] for d in json.load(sys.stdin) if d['name'].endswith('.jsonl')))"); do
  [ -s "$DATA/blimp/$uid.jsonl" ] || curl -fsSL -o "$DATA/blimp/$uid.jsonl" "$BL/$uid.jsonl"
done
python3 - "$DATA/blimp" <<'PY'
import json, sys
from pathlib import Path
rows = []
for f in sorted(Path(sys.argv[1]).glob("*.jsonl")):
    r = json.loads(f.open().readline())
    rows.append({"uid": r["UID"], "linguistics_term": r["linguistics_term"], "field": r["field"],
                 "one_prefix": r["one_prefix_method"]})
(Path(sys.argv[1]) / "index.json").write_text(json.dumps(rows, indent=1))
print(f"{len(rows)} BLiMP paradigms, {sum(r['one_prefix'] for r in rows)} with a one-prefix formulation")
PY
ls "$DATA/sva"
