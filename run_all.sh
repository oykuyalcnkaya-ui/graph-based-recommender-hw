#!/usr/bin/env bash
# Every number of the report. About 25 minutes with four CPU cores. Start with an empty mlflow_report.db for a clean log.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
LOG=runs/logs; mkdir -p "$LOG"
step() { echo "start  $1 ${2:-} ${3:-}"; $PY -W ignore "$1" ${2:-} ${3:-} > "$LOG/$(basename "$1" .py)${3:+_$3}${2:+_$2}.txt" 2>&1; echo "done   $1 ${2:-} ${3:-}"; }
all() { local bad=0; for p in "$@"; do wait "$p" || bad=1; done; [ $bad = 0 ] || { echo "A step failed, see $LOG"; exit 1; }; }

for p in popular walk knn ease lightgcn; do step 8_main_model/8a_tuning.py $p; done      # baselines
step 8_main_model/8a_tuning.py mf & a=$!; step 8_main_model/8_main_model.py seed 2026 & b=$!
step 8_main_model/8_main_model.py seed 2027 & c=$!; step 8_main_model/8_main_model.py seed 2028 & d=$!; all $a $b $c $d
step 8_main_model/8_main_model.py report & a=$!; step 9_time_split/9_time_split.py & b=$!
step 10_graph_experiments/10_graph_experiments.py & c=$!; step 8_main_model/8a_tuning.py towers & d=$!; all $a $b $c $d
step 8_main_model/8a_tuning.py trees & a=$!; step 11_errors/11_errors.py & b=$!; step 12_submission/12_submission.py & c=$!; step 13_click_spikes/13_click_spikes.py & d=$!; all $a $b $c $d
step 14_card_rule/14_card_rule.py valid 2026 & a=$!; step 14_card_rule/14_card_rule.py valid 2027 & b=$!; step 14_card_rule/14_card_rule.py valid 2028 & c=$!; all $a $b $c
step 14_card_rule/14_card_rule.py report; step 15_planted_errors/15_planted_errors.py
$PY explain.py --user Q45585
