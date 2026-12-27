# Two-stage and graph-based recommendation of context cards

Authors: Sudenaz Bayırlı and Öykü Yalçınkaya (course VBA343E)  
Repository: `graph-based-recommender-hw`

For an artwork on screen, rank the ten context cards that best help a visitor understand it.
1,112 artworks, 1,678 cards, 14,015 links, 1.9 million Wikipedia reader clicks (December 2025 to November 2026).

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ./make_smoke.sh                        # whole pipeline with one seed and short training
    ./run_all.sh                           # every new number of the report, about 25 minutes
    python explain.py --user Q45585        # why these ten cards? Also takes a title: --user "starry night"

Every script also runs alone, from any folder, for example `python 8_main_model/8_main_model.py`. No GPU or internet is needed.
On Windows, run the two `.sh` files in Git Bash.

## Where each task is

| Task in the brief | Code | Results |
|---|---|---|
| 1 Evaluation and baselines | `common.py`, `7_run_id_…`, `8_main_model/8a_tuning.py`, `9_time_split/` | `runs/results.csv`, `runs/tuning_*.csv`, `runs/time_split.csv` |
| 2 Main model | `main_model.py`, `8_main_model/8_main_model.py`, `docs/hypotheses.md` | `runs/results.csv`, `runs/tests.csv` |
| 3 Graph models | `3_run_id_…`, `10_graph_experiments/`, `13_click_spikes/` | `runs/depth.csv`, `runs/graph_groups.csv`, `runs/without_spikes.csv` |
| 4 Forensics | `13_click_spikes/`, `15_planted_errors/`, `11_errors/`, `explain.py` | `runs/click_spikes.csv`, `runs/planted_errors.csv`, `runs/errors.csv` |
| 5 Constraint | `14_card_rule/`, `5_run_id_…` | `runs/card_rule.csv`; our own rule (two cards per type), because no constraint was issued |
| 6 Submission | `12_submission/` | `submission.csv` |
| 7 Report | `report/` | `report/report.docx`, `report/report.pdf` |

## Submitted on 23 December, and what is new

Folders `1_run_id_…` to `7_run_id_…` (without number 4), `0_results_table.py`, `data/submission.csv`, `mlflow_final.db` and the one-pager are the
version we handed in. We made two code changes there: each script now finds `common.py` from its own folder, and folder 3 no longer has its last test.
Folder 4 was replaced by `13_click_spikes/`. The cards and the baseline settings were corrected after we handed them in, so these scripts now give
slightly different numbers from the one-pager.
Everything else is newer: the two-tower main model (NDCG@10 0.873, against 0.855), matrix factorization with graded targets
(0.613, against 0.378 with the old targets), the time split, more graph experiments, the test with planted errors, and the new
`submission.csv`, which follows our two-card rule (NDCG@10 0.867 with the rule).

## Good to know

- Readers are anonymous, so scores are per artwork. In `submission.csv`, `user_id` holds the artwork ID.
- The 14_card_rule scores for the validation artworks are made with `python 14_card_rule/14_card_rule.py valid 2026` (also 2027 and 2028).
- `python 8_main_model/8a_tuning.py walk` (or `knn`, `ease`, `popular`, `lightgcn`, `mf`, `towers`, `trees`) repeats the tuning.
- New run IDs are the first six characters of the runs in `mlflow_report.db`; those of 23 December are in `mlflow_final.db`.
  Look at them with `mlflow ui --backend-store-uri sqlite:///mlflow_report.db`.
- Running a script again logs new run IDs. Rebuild the report afterwards: `python report/figures.py && python report/build_report.py`.
- `runs/scores_*.npz` is not in Git because it is large. Scripts 10 to 14 need it: run `python 8_main_model/8_main_model.py` first (about 5 minutes).
- LightGCN and the two-tower network start from random numbers, so the third decimal can differ on another computer.
- `issued_copy/` is a separate pipeline for a file pair in the brief's format (`interactions.csv`, `items.csv` with timestamps).
  It is only needed if the instructor sends an issued copy. See its README.
