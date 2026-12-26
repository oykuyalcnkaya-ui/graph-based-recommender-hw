"""1. Two stages: stage 1 takes the artwork's linked cards, stage 2 ranks them, the random walk fills short lists."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
import time

from common import *  # noqa: E402

relevant = gain[TEST] > 0
n_rel = relevant.sum(1)
linked = own[TEST] & clickable[TEST]
print(f"Stage 1: {linked.sum(1).mean():.1f} of {nC:,} cards per artwork; "
      f"recall {((relevant & own[TEST]).sum(1) / n_rel).mean():.1%}")

fill = fill_scores()
s = np.where(clickable[TEST], 10 * own[TEST] + fill[TEST], -1e9)      # linked cards first, then random-walk order
top200 = np.argsort(-s, 1)[:, :200]
print(f"Recall if 200 cards are kept: {(np.take_along_axis(relevant, top200, 1).sum(1) / n_rel).mean():.1%}")

t = time.time()
ranked = final_scores()
print(f"Stage 2: {(time.time() - t) / nA * 1000:.2f} ms per artwork")
print(f"Lists with fewer than ten linked cards: {(linked.sum(1) < K).mean():.0%} (filled by the random walk)")
print("Final lists:", evaluate(top10(ranked + fill, TEST), TEST).mean().round(3).to_dict())
