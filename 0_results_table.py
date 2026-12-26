"""Full-catalog results: the score table at the top of the one-pager."""
from common import *

F = final_scores() + fill_scores()
lists = {
    "MostPopular": [top10(fit_popular(TUNING), TEST, True)],
    "RecentPopular": [top10(fit_popular(TUNING, months=9), TEST, True)],
    "ItemKNN": [top10(fit_itemknn(TUNING), TEST, True)],
    "EASE": [top10(fit_ease(TUNING), TEST, True)],
    "Factorization (iALS)": [top10(fit_ials(TUNING), TEST, True)],
    "Main (final model)": [top10(F, TEST)],
    "Random walk (RP3beta)": [top10(fit_random_walk(TUNING), TEST, True)],
    "LightGCN (3 seeds)": [top10(fit_lightgcn(TUNING, seed=s), TEST, True) for s in (2026, 2027, 2028)],
    "Constrained": [capped_top10(F, TEST, 2)],
}
rows, per_artwork = [], {}
for name, runs in lists.items():
    m = sum(evaluate(x, TEST) for x in runs) / len(runs)
    lo, hi = bootstrap(m.ndcg)
    per_artwork[name] = m.ndcg
    rows.append(dict(method=name, **m.mean(), ci_low=lo, ci_high=hi, coverage=np.mean([len(np.unique(x)) / nC for x in runs]),
                     diversity=np.mean([variety(x, TEST).mean() for x in runs])))
table = pd.DataFrame(rows)
table.to_csv(HERE / "results_table.csv", index=False)
print(table.round(3).to_string(index=False))
d = per_artwork["Main (final model)"] - per_artwork["Random walk (RP3beta)"]
lo, hi = bootstrap(d)
print(f"\nMain - best baseline (RP3beta): {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], sign-flip p = {sign_flip_p(d):.4f}")
