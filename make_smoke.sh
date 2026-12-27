#!/usr/bin/env bash
# Tests the whole pipeline with one seed and short training. Target: under 10 minutes on a laptop CPU.
# Its scores are not the reported ones; they go to runs_smoke/ and mlflow_smoke.db.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export SMOKE=1 OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
start=$(date +%s)
rm -rf runs_smoke mlflow_smoke.db
run() { echo; echo "=== $*"; $PY -W ignore "$@" 2>&1 | grep -v " mlflow\.\| alembic\." ; }
cp data/submission.csv /tmp/submission_keep.$$
for f in [1-6]_run_id_*/*.py; do run "$f"; done      # the scripts submitted on 23 December
cp /tmp/submission_keep.$$ data/submission.csv; rm /tmp/submission_keep.$$
run 8_main_model/8a_tuning.py knn
run 8_main_model/8a_tuning.py mf
run 8_main_model/8a_tuning.py towers
run 8_main_model/8a_tuning.py trees
run 8_main_model/8_main_model.py
run 9_time_split/9_time_split.py
run 10_graph_experiments/10_graph_experiments.py
run 11_errors/11_errors.py
run 12_submission/12_submission.py
run 13_click_spikes/13_click_spikes.py
run 14_card_rule/14_card_rule.py
run 15_planted_errors/15_planted_errors.py
run explain.py --user Q45585
echo; echo "Smoke run finished in $(( $(date +%s) - start )) s"
