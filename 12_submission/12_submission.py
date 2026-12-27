"""12. Submission of the main model: ten cards for each of the 1,112 artworks, scores averaged over the seeds.

At most two cards of one type in a list; script 14 tests this limit and shows why we chose it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

S = np.mean([np.load(track.OUT / f"scores_{s}.npz")["all"] for s in SEEDS], 0)
LIMIT = 2
free = np.argsort(-S, 1, kind="stable")[:, :K]
lists = capped_top10(S, range(nA), LIMIT, only_clickable=False)
most = lambda L: np.array([np.bincount(type_of[a, r]).max() for a, r in enumerate(L)])
assert most(lists).max() <= LIMIT
t = pd.DataFrame(dict(user_id=np.repeat(artworks, K), rank=np.tile(np.arange(1, K + 1), nA),
                      item_id=np.array(card_ids)[lists].ravel(), score=np.take_along_axis(S, lists, 1).ravel().round(5)))
path = track.OUT / "submission_smoke.csv" if SMOKE else HERE / "submission.csv"
t.to_csv(path, index=False)
ok = (t.groupby("user_id").item_id.nunique() == K) & t.item_id.isin(card_ids).groupby(t.user_id).all() & (t.groupby("user_id").score.min() > -9)
kept = np.mean([len(set(x) & set(y)) / K for x, y in zip(lists, free)])
old = pd.read_csv(HERE / "data" / "submission.csv")
same = len(t.merge(old, on=["user_id", "item_id"])) / len(t)
r = track.log("submission", dict(rows=len(t), valid_artworks=ok.sum(), limit=LIMIT, lists_changed_by_rule=(most(free) > LIMIT).mean(), cards_kept=kept, overlap_with_23_december=same))
print(f"{path.name}: {len(t):,} rows, {ok.sum():,} of {nA:,} artworks valid, {(most(free) > LIMIT).mean():.0%} of the lists changed by the two-card rule and {kept:.0%} of all cards stayed; {same:.0%} of the cards were also in the file of 23 December, run {r}")
