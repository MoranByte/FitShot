#!/usr/bin/env bash
set -euo pipefail
out=$(mktemp -d)
echo "$out"
model="$out/tiny"
python scripts/tiny_fixture.py "$model"
python -m fitshot.run_fitshot retrieve comment "$model" "$out/ranks"
args=(--config "$model" --model "$model")
python -m fitshot.run_fitshot generate comment "$model" "$out/generated" --input "$out/ranks" "${args[@]}" --memory-fraction .035 --kv-blocks 48
python -m fitshot.run_fitshot replay comment "$model" "$out/scored" --input "$out/generated" "${args[@]}" --device cpu
bash scripts/run_evaluation.sh "$out/scored" > "$out/report.json"
python - "$out" <<'PY'
import json,sys
from pathlib import Path
path=Path(sys.argv[1])
report=json.loads((path/'report.json').read_text())
assert report['samples']==3
assert report['methods']['FitShot']==report['sensitivity']['N8_alpha0.6']
for r in map(json.loads,(path/'generated').open()):
    assert len(r['trials'])==5
    for t in r['trials']:
        assert t['probability_status']=='complete'
        assert len(t['generated_token_ids'])==len(t['generated_token_logprobs'])
print("Validated three examples with five candidates each")
PY
