"""12. Submission of the main model: ten cards for each of the 1,112 artworks, scores averaged over the seeds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

S = np.mean([np.load(track.OUT / f"scores_{s}.npz")["all"] for s in SEEDS], 0)
lists = np.argsort(-S, 1, kind="stable")[:, :K]
t = pd.DataFrame(dict(user_id=np.repeat(artworks, K), rank=np.tile(np.arange(1, K + 1), nA),
                      item_id=np.array(card_ids)[lists].ravel(), score=np.take_along_axis(S, lists, 1).ravel().round(5)))
path = track.OUT / "submission_smoke.csv" if SMOKE else HERE / "submission.csv"
t.to_csv(path, index=False)
ok = (t.groupby("user_id").item_id.nunique() == K) & t.item_id.isin(card_ids).groupby(t.user_id).all() & (t.groupby("user_id").score.min() > -9)
old = pd.read_csv(HERE / "data" / "submission.csv")
same = len(t.merge(old, on=["user_id", "item_id"])) / len(t)
r = track.log("submission", dict(rows=len(t), valid_artworks=ok.sum(), overlap_with_23_december=same))
print(f"{path.name}: {len(t):,} rows, {ok.sum():,} of {nA:,} artworks valid, {same:.0%} of the cards were also in the file of 23 December, run {r}")
