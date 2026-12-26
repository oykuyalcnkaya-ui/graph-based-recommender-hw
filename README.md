# Two-stage and graph-based recommendation of context cards

For an artwork on screen, rank the ten context cards that best help a visitor understand it.
1,112 artworks, 1,526 cards, 13,686 links, 1.8 million Wikipedia reader clicks (December 2025 to November 2026).

## Run

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    ./make_smoke.sh                        # whole pipeline with one seed and short training
    ./run_all.sh                           # every new number of the report, about 20 minutes
    python explain.py --user Q45585        # why these ten cards? Also takes a title: --user "The Starry Night"

Every script also runs alone, from any folder, for example `python 8_main_model/8_main_model.py`. No GPU or internet is needed.
On Windows, run the two `.sh` files in Git Bash.

## Where each task is

| Task in the brief | Code | Results |
|---|---|---|
| 1 Evaluation and baselines | `common.py`, `7_run_id_…`, `8_main_model/8a_tuning.py`, `9_time_split/` | `runs/results.csv`, `runs/tuning_*.csv`, `runs/time_split.csv` |
| 2 Main model | `main_model.py`, `8_main_model/8_main_model.py`, `docs/hypotheses.md` | `runs/results.csv`, `runs/tests.csv` |
| 3 Graph models | `3_run_id_…`, `10_graph_experiments/` | `runs/depth.csv`, `runs/graph_groups.csv`, `runs/without_flagged.csv` |
| 4 Forensics | `4_run_id_…`, `11_errors/`, `explain.py` | `data/removed_cards.csv`, `runs/errors.csv` |
| 5 Constraint | `5_run_id_…` | stand-in rule (two cards per type), because no constraint was issued |
| 6 Submission | `12_submission/` | `submission.csv` |
| 7 Report | `report/` | `report/report.docx`, `report/report.pdf` |

## Submitted on 23 December, and what is new

Folders `1_run_id_…` to `7_run_id_…`, `0_results_table.py`, `data/submission.csv`, `mlflow_final.db` and the one-pager are the
version we handed in. The only code change there is a line that lets each script find `common.py` from its own folder; the numbers are the same.
Everything else is newer: the two-tower main model (NDCG@10 0.875, against 0.855), matrix factorization with graded targets
(0.638, against 0.403), the time split, more graph experiments and the new `submission.csv`.

## Good to know

- Readers are anonymous, so scores are per artwork. In `submission.csv`, `user_id` holds the artwork ID.
- New run IDs are the first six characters of the runs in `mlflow_report.db`; those of 23 December are in `mlflow_final.db`.
  Look at them with `mlflow ui --backend-store-uri sqlite:///mlflow_report.db`.
- Running a script again logs new run IDs. Rebuild the report afterwards: `python report/figures.py && python report/build_report.py`.
- `runs/scores_*.npz` is not in Git because it is large. Scripts 10, 11 and 12 need it: run `python 8_main_model/8_main_model.py` first (about 5 minutes).
- LightGCN and the two-tower network start from random numbers, so the third decimal can differ on another computer.
- `issued_copy/` is a separate pipeline for a file pair in the brief's format (`interactions.csv`, `items.csv` with timestamps).
  It is only needed if the instructor sends an issued copy. See its README.
