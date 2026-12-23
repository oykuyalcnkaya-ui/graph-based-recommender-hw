# Two-stage and graph-based recommendation: Wikipedia art editors

Recommends the next *new* article to a Wikipedia editor, from the articles behind our art-context project
(artworks, artists, movements, subjects, influences).

## Setup
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run
| Command | What it does |
|---|---|
| `./make_smoke.sh` | Whole pipeline on a 1,200-user sample with tiny grids |
| `python -m rec.cli all --config configs/full.json` | Full run. Or one stage: `check graph models forensics graph_exp constraint submit` |
| `python explain.py --user <id>` | History, top 10, score parts and the items that linked each one |
| `python scripts/selftest_forensics.py` | Detector precision and recall on modifications we plant ourselves |
| `mlflow ui --backend-store-uri sqlite:///mlflow.db` | Browse the logged runs |

When the issued copy arrives, put its `interactions.csv` and `items.csv` in `data_issued/` and change `"data"` in
`configs/full.json`. Use new `out` and `experiment` names too, so its runs never mix with the CP0 rehearsal.

## Where each task lives
| Task | Code |
|---|---|
| 1 Evaluation, baselines | `rec/data.py`, `rec/metrics.py`, `rec/models.py` |
| 2 Two-stage model, ablations | `rec/neural.py`, `rec/twostage.py`, `rec/pipeline.py` |
| 3 Graph | `rec/graph.py`, `LightGCN` in `rec/neural.py` |
| 4 Forensics | `rec/forensics.py`, `rec/inject.py`, `explain.py` |
| 5 Constraint | `rec/constraint.py` |
| 6 Submission | `submission` in `rec/pipeline.py` |

## Choices to be able to defend
- **Target** is an item the user never touched before the window. Seen items are masked for every model.
- **Split** is by global time: train, then a validation window, then a test window. Settings are chosen on validation,
  the model is refitted on train + validation, and the test window is scored once.
- **Recall@10** divides by all of a user's targets, so it cannot reach 1 for users with more than 10.
- **Final score** = z(gSASRec) + w_ret x z(retrieval fusion) + w_pop x z(recent popularity), inside the 200 candidates.
- **P-values** are paired sign-flip tests over users, Holm-corrected within each table.

## Rehearsal on the CP0 data (not for the report)
Full run on our own upload, 1,226 test users, to prove the pipeline works. Tables are in `docs/rehearsal/`.
Best baseline: iALS, NDCG@10 0.0594. Two-stage: 0.0551. The gap is not significant, and removing the gSASRec
re-ranker improves the two-stage model. The retrieval weight was chosen at the edge of its grid, so the grid is now wider.

## Week 12 one-pager

Uses the unchanged project interactions (45,040 rows, 3,563 users, 221 cards; no timestamps) and the exam notebook's own split and metrics.

```bash
python scripts/rebuild_interactions.py   # writes data/, checks the counts against the notebook
python onepager.py check                 # re-runs the notebook's scores
python onepager.py tune                  # validation split only
python onepager_test.py test             # then: layers, extras
python explain.py --user 100
python scripts/fill_form.py "Week 12 - Project One-Pager.docx" filled.docx
```

Tables land in `runs/onepager/`; each score's run ID is in `mlflow.db`. `make_smoke.sh` covers the earlier time-split pipeline, not these scripts.
