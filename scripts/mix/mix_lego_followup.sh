#!/bin/bash
set -uo pipefail
RUN="${1:?run dir}"; STEPS="${2:?space-separated steps}"; KS="${3:-k32}"
python -m pdec.collect "$RUN/prune" --threshold 0.9 > "$RUN/prune/collect.log" 2>&1
for S in $STEPS; do
  R=$(python -c "import json; t=json.load(open('$RUN/prune/timeline.json')); rows=t if isinstance(t,list) else t.get('rows',t); print(next(r['run'] for r in rows if 'step$S/' in r['run']))")
  echo "[$(date +%T)] step $S -> $R"
  { [ -f "$R/extract/ir.json" ] && [ -f "$R/extract/EVIDENCE.md" ]; } || python -m pdec.extract --run "$R" --device cpu > "$R/extract.log" 2>&1
  mkdir -p "$R/semantics"
  [ -f "$R/semantics/harness_results.json" ] || { python -m pdec.mix.lego_rolemap --run "$R" --source graph \
      --write_semantics "$R/semantics/semantics.py" > "$R/semantics/rolemap.log" 2>&1 && python -m pdec.harness \
      --device cpu --n_batches 4 --batch_size 64 --run "$R" --semantics "$R/semantics/semantics.py" \
      --out "$R/semantics/harness_results.json" > "$R/semantics/harness.log" 2>&1; }
  for K in $KS; do
    SAE="$RUN/sae/step$S/$K"; D="$R/sae_$K"; mkdir -p "$D"
    [ -f "$SAE/metrics.json" ] || { echo "  no SAE $SAE"; continue; }
    [ -f "$D/sae_eval.json" ] || python -m pdec.sae eval --run "$R" --sae "$SAE" --device cpu --out "$D/sae_eval.json" > "$D/eval.log" 2>&1
    [ -f "$D/features/features.json" ] || python -m pdec.sae features --attr total --run "$R" --sae "$SAE" --device cpu --out "$D/features" > "$D/features.log" 2>&1
    [ -f "$D/features/featmap.json" ] || python -m pdec.mix.lego_featmap --run "$R" --sae "$SAE" --features_dir "$D/features" --out_semantics "$D/features.py" > "$D/featmap.log" 2>&1
    [ -f "$D/features_harness.json" ] || python -m pdec.harness --device cpu --n_batches 4 --batch_size 64 --run "$R" --semantics "$D/features.py" --sae "$SAE" --out "$D/features_harness.json" > "$D/harness.log" 2>&1
  done
done
echo "[$(date +%T)] done"
