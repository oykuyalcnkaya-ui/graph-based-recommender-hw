"""5. Business rule: at most c cards of one type per list. Eight limits, chosen on validation, measured on test."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
from common import *  # noqa: E402

ranked = final_scores()
valid_scores, test_scores = ranked + fill_scores(TRAIN), ranked + fill_scores(TUNING)
base_valid = evaluate(top10(valid_scores, VALID), VALID).ndcg.to_numpy()
base_lists = top10(test_scores, TEST)
base_test = evaluate(base_lists, TEST).ndcg.to_numpy()

chosen, rows = None, []
for cap in range(9, 1, -1):
    d = evaluate(capped_top10(valid_scores, VALID, cap), VALID).ndcg.to_numpy() - base_valid
    lo = bootstrap(d)[0]
    if -lo <= 0.05 * base_valid.mean():          # even the pessimistic loss stays within 5%
        chosen = cap
    rows.append(dict(limit=cap, validation_ndcg=(base_valid + d).mean(), change=d.mean(), ci_low=lo))
print(pd.DataFrame(rows).round(4).to_string(index=False))

lists = capped_top10(test_scores, TEST, chosen)
largest = lambda L: np.array([np.bincount(type_of[a, r]).max() for a, r in zip(TEST, L)])
print(f"\nChosen on validation: at most {chosen} cards of one type")
print(f"Test NDCG@10: {base_test.mean():.3f} -> {evaluate(lists, TEST).ndcg.mean():.3f}")
print(f"Lists that obey: {(largest(base_lists) <= chosen).mean():.0%} -> {(largest(lists) <= chosen).mean():.0%}")
print(f"Variety: {variety(base_lists, TEST).mean():.2f} -> {variety(lists, TEST).mean():.2f} bits")
