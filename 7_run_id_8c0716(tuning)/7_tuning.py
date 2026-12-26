"""7. Tuning: settings are chosen on the tuning half only (421 training and 105 validation artworks)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
from itertools import product

from common import *  # noqa: E402

print(f"Artworks: {len(TRAIN)} training, {len(VALID)} validation, {len(TEST)} test")
fill = fill_scores(TRAIN)


def click_weights(rows):
    """Mean relative clicks of each card type on the given artworks, scaled so the top type gets 1."""
    k = own[rows] & clickable[rows]
    best = np.where(k, gain[rows], 0).max(1, keepdims=True)
    use = (best[:, 0] > 0) & (k.sum(1) >= 3)
    g, k, t = (gain[rows] / np.maximum(best, 1e-9))[use], k[use], type_of[rows][use]
    w = {name: float(g[k & (t == i)].mean()) for i, name in enumerate(type_names)}
    return {name: x / max(w.values()) for name, x in w.items()}


print("\nClick weight per card type, all tuning artworks:", {k: round(x, 3) for k, x in click_weights(TUNING).items()})
print("The project file has:", {k: round(x, 3) for k, x in sorted(v2.TYPE_W.items())})
v2.TYPE_W.update(click_weights(TRAIN))      # for this check, learn the weights without the validation artworks
print("\nFinal model, strength of the click weight per card type (0 = off):")
for power in (0, 0.25, 0.5, 1, 2, 4):
    m = evaluate(top10(final_scores(dict(v2.FINAL_V2, type_pow=power)) + fill, VALID), VALID)
    print(f"  {power:<4} validation NDCG@10 = {m.ndcg.mean():.3f}")

GRIDS = {     # part of the grid around each chosen setting; the full search is in runs/tuning_walk.csv, tuning_knn.csv, …
    "RecentPopular": (fit_popular, dict(months=[1, 2, 3, 6, 9])),
    "ItemKNN": (fit_itemknn, dict(weight=[10, 30], k=[10, 20, 40], shrink=[30, 100])),
    "EASE": (fit_ease, dict(weight=[2, 3, 5], lam=[0.1, 0.3, 1, 3])),
    "Factorization (iALS)": (fit_ials, dict(weight=[10, 30], dim=[48, 96], reg=[10, 30])),
    "Random walk (RP3beta)": (fit_random_walk, dict(weight=[3, 10, 30], alpha=[1, 1.5, 2], beta=[0.3, 0.6, 0.9])),
    "LightGCN": (fit_lightgcn, dict(weight=[3, 10, 30], layers=[1, 2, 3])),
}
print("\nBaselines, best setting on validation:")
for name, (fit, grid) in GRIDS.items():
    tried = []
    for values in product(*grid.values()):
        setting = dict(zip(grid, values))
        tried.append((evaluate(top10(fit(TRAIN, **setting), VALID, True), VALID).ndcg.mean(), setting))
    best = max(tried, key=lambda x: x[0])
    print(f"  {name:22s} {best[0]:.3f}  {best[1]}  ({len(tried)} settings)")
