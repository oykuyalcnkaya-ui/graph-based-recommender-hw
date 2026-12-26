"""4. Forensics: wrong influence cards in the old data, which IDs they affect, and where the model misses cards."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
from common import *  # noqa: E402

before = pd.read_csv(HERE / "data" / "cards_before_fix.csv", usecols=["artwork_qid", "context_qid", "relation_type"])
checked = pd.read_csv(HERE / "data" / "influence_cards_classified.csv")     # every old influence card against Wikidata
wrong = checked[checked.group == "no influence link"]
removed = pd.read_csv(HERE / "data" / "removed_cards.csv")
print(f"Old file: {len(before):,} cards, {len(checked):,} influence cards, {len(wrong):,} without a stated link")
print(f"Removed in the rebuild: {len(removed):,} cards on {removed.artwork_qid.nunique()} artworks (IDs in data/removed_cards.csv)")
print(removed.relation_type.value_counts().to_string())
print(f"Corrected file: {len(cards):,} cards")

links = removed[removed.artwork_qid.isin(A) & removed.context_qid.isin(C)]
old = own.copy()
old[links.artwork_qid.map(A), links.context_qid.map(C)] = True
s = fit_random_walk(TUNING, links=old)[TEST]
s = s + np.random.default_rng(0).random(s.shape) * 1e-9
s = (s - s.min(1, keepdims=True)) / (np.ptp(s, 1)[:, None] + 1e-12) + 10 * old[TEST]
s[~clickable[TEST]] = -1e9
bad = evaluate(np.argsort(-s, 1)[:, :K], TEST).ndcg.mean()
good = evaluate(top10(fit_random_walk(TUNING), TEST, True), TEST).ndcg.mean()
print(f"\nRandom walk NDCG@10: {good:.3f} with the corrected cards, {bad:.3f} with the wrong cards put back")

lists = top10(final_scores() + fill_scores(), TEST)
shown = np.zeros((len(TEST), nC), bool)
np.put_along_axis(shown, lists, True, 1)
rel, linked = gain[TEST] > 0, own[TEST]
print(f"\nFinal model finds {shown[rel & linked].mean():.0%} of the {(rel & linked).sum()} relevant linked cards "
      f"and {shown[rel & ~linked].mean():.0%} of the {(rel & ~linked).sum()} unlinked ones")
for i, name in enumerate(type_names):
    k = rel & (type_of[TEST] == i)
    print(f"  {name:18s} {k.sum():4d} relevant, {shown[k].mean():.0%} found")
