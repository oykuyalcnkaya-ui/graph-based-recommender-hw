#!/usr/bin/env bash
# Runs the whole pipeline on a small sample with tiny grids. Target: under 10 minutes on a laptop CPU.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
start=$(date +%s)
rm -rf runs/smoke data_smoke
$PY scripts/make_sample.py --data "${DATA:-data}" --out data_smoke
$PY -m rec.cli all --config configs/smoke.json
$PY scripts/selftest_forensics.py --data data_smoke --seeds 1
USER_ID=$($PY -c "import pandas as pd; print(pd.read_csv('data_smoke/interactions.csv', dtype=str).user_id.value_counts().index[3])")
$PY explain.py --user "$USER_ID" --config configs/smoke.json
echo "Smoke run finished in $(( $(date +%s) - start )) s"
