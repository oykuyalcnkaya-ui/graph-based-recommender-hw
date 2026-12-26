"""8a. Tuning on validation: the baselines, the two-tower network and the re-ranker.

python 8a_tuning.py walk | knn | ease | popular | lightgcn | mf | towers | trees     (one part at a time, so the parts can run in parallel)
"""
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

score = lambda S, first=False: evaluate(top10(S, VALID, first), VALID).ndcg.mean()
GRIDS = {
    "walk": (fit_random_walk, dict(weight=[3, 10, 30, 100], alpha=[1, 1.5, 2, 2.5], beta=[0, 0.3, 0.6, 0.9])),
    "knn": (fit_itemknn, dict(weight=[10, 30, 100, 300, 1000, 3000], k=[5, 10, 20, 40], shrink=[30, 100, 300, 1000, 3000, 10000])),
    "ease": (fit_ease, dict(weight=[0, 1, 2, 3, 5, 10, 30], lam=[0.1, 0.3, 1, 3, 10, 100])),
    "popular": (fit_popular, dict(months=[None, 1, 2, 3, 6, 9])),
    "lightgcn": (fit_lightgcn, dict(weight=[3, 10, 30, 100], layers=[1, 2, 3])),
}
part = sys.argv[1] if len(sys.argv) > 1 else "mf"
rows = []
if part in GRIDS:
    fit, grid = GRIDS[part]
    tries = [dict(zip(grid, v)) for v in product(*grid.values())]
    for g in tries[:1] if SMOKE else tries:
        S = fit(TRAIN, **g)
        rows += [dict({k: "all" if v is None else v for k, v in g.items()}, linked_first=f, ndcg=score(S, f)) for f in (False, True)]
elif part == "mf":
    grid = [dict(weight=w, dim=d, reg=r) for w in (10, 30, 100) for d in (48, 96, 192) for r in (3, 10, 30)]
    for g in grid[:1] if SMOKE else grid:
        S = fit_ials(TRAIN, graded=True, **g)
        rows += [dict(g, linked_first=f, ndcg=score(S, f)) for f in (False, True)]
elif part == "towers":
    tries = [{}, dict(link_weight=0.3), dict(link_weight=3.0), dict(dim=32), dict(epochs=300), dict(dropout=0.5), dict(l2=0.05)]
    for t in tries[:1] if SMOKE else tries:
        for seed in SEEDS[:2]:
            S = fit_two_tower(TRAIN, seed, **t)
            keep, rel = candidates(S), gain > 0
            rows.append(dict(setting=str(t or "chosen"), seed=seed, ndcg=score(S),
                             recall_200=((rel & keep)[VALID].sum(1) / rel[VALID].sum(1)).mean()))
else:
    tries = [{}, dict(max_leaf_nodes=7), dict(min_samples_leaf=20), dict(max_iter=200), dict(max_iter=50)]
    for seed in SEEDS:
        X, y = training_table(TRAIN, seed)
        _, a, c, x = candidate_table(VALID, TRAIN, seed)
        for t in tries[:1] if SMOKE else tries:
            rows.append(dict(setting=str(t or "chosen"), seed=seed, ndcg=score(as_matrix(a, c, fit_trees(X, y, seed, **t)(x)))))
        rows.append(dict(setting="project model", seed=seed, ndcg=score(project_scores(TRAIN) + fill_scores(TRAIN))))
t = pd.DataFrame(rows)
keys = [c for c in t.columns if c not in ("seed", "ndcg", "recall_200")]
t = t.groupby(keys, as_index=False).mean().drop(columns="seed", errors="ignore").sort_values("ndcg", ascending=False)
t.to_csv(track.OUT / f"tuning_{part}.csv", index=False)
print(t.round(4).to_string(index=False))
track.log(f"tuning_{part}", dict(best_validation_ndcg=t.ndcg.max(), settings=len(t)), t.iloc[0].to_dict())
