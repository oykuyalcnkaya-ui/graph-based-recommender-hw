# Code for "Experiments and progress"

One file per section of the one-pager. Each file prints the numbers of its section.

| Section | File | Prints |
|---|---|---|
| Score table | `0_results_table.py` | all nine methods, confidence intervals, main vs best baseline |
| Two stages | `1_two_stages.py` | recall of stage 1, cost of stage 2, final scores |
| Ablations | `2_ablations.py` | score without each part, paired tests |
| Graph models | `3_graph_models.py` | random walk, LightGCN depth, groups, wrong cards put back |
| Forensics | `4_forensics.py` | wrong influence cards, affected artworks, missed cards |
| Business rule | `5_business_rule.py` | eight limits on validation, chosen limit on test |
| Submission | `6_submission.py` | writes `submission.csv`; `--user Q45585` explains one artwork |
| Tuning | `7_tuning.py` | settings chosen on validation |

`common.py` holds what they share: data loading, the split, the models and the metrics.
`project/` holds unchanged files from our project. The section files use `ablation_study.py`, `final_model.py`,
`final_model_v2.py` and `type_prior_clicks.csv`; the others show how the data and the model were made, and need
the full project folder to run.

## Run

    pip install -r requirements.txt
    python 1_two_stages.py

No internet or GPU is needed.

## Good to know

- Users are anonymous Wikipedia readers. Scores are per artwork (534 test artworks). In `submission.csv`,
  `user_id` holds the artwork ID.
- `7_tuning.py` searches a part of the grid around each chosen setting. The full search is in `data/tuning_full.csv`.
- LightGCN is trained from random starts, so its scores can differ in the third decimal on another computer.
- The run IDs of the one-pager are the first six characters of the runs in `mlflow_final.db`
  (`mlflow ui --backend-store-uri sqlite:///mlflow_final.db`). These files print results and do not log new runs.
