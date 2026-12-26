"""2. Ablations: remove one part of the final model at a time and rank the same 534 test artworks again."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
from common import *  # noqa: E402

FULL = v2.FINAL_V2
PARTS = {
    "click weight per card type": dict(FULL, type_pow=0),
    "text similarity": dict(FULL, a_text=0.0),
    "graph closeness (PPR)": dict(FULL, a_text=1.0),
    "variety rule": dict(FULL, gamma_div=0.0, max_per_type=99),
}
fill = fill_scores()
ndcg = lambda cfg: evaluate(top10(final_scores(cfg) + fill, TEST), TEST).ndcg.to_numpy()
full, rows = ndcg(FULL), []
for name, cfg in PARTS.items():
    d = ndcg(cfg) - full
    lo, hi = bootstrap(d)
    rows.append(dict(removed=name, ndcg=(full + d).mean(), change=d.mean(), ci_low=lo, ci_high=hi, p=sign_flip_p(d)))
t = pd.DataFrame(rows)
order = t.p.sort_values().index                                      # Holm correction over the four tests
t.loc[order, "p_holm"] = np.minimum(np.maximum.accumulate(t.p[order] * np.arange(len(t), 0, -1)), 1)
print(f"Full model: NDCG@10 = {full.mean():.3f}\n{t.round(4).to_string(index=False)}")
