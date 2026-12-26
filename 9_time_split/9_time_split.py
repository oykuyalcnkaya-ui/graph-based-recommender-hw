"""9. Time split. Settings are not tuned again; only the clicks used for training and testing change.

Same artworks:  train on months 1-9, test on months 10-12 of all artworks with clicks. Shows how much is only repetition.
New artworks:   train on months 1-9 of the tuning artworks, test on months 10-12 of the held-out artworks.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

past, future = np.log2(1 + clicks[:9].sum(0)), np.log2(1 + clicks[9:].sum(0))
seen = (past > 0).any(1) & (future > 0).any(1)
pairs = future[seen] > 0
print(f"{seen.sum()} artworks have clicks in both periods; {(past[seen] > 0)[pairs].mean():.1%} of the later pairs were already clicked before")
clicks[3:], clicks[:3] = clicks[:9].copy(), 0       # RecentPopular must not see months 10-12
rows = []


def add(split, name, lists, test, train_labels):
    gain[:] = future
    m = sum(evaluate(x, test) for x in lists) / len(lists)
    gain[:] = train_labels
    lo, hi = bootstrap(m.ndcg)
    row = dict(m.mean(), ci_low=lo, ci_high=hi, artworks=len(test))
    rows.append(dict(split=split, method=name, **row, run=track.log(f"time_{split}_{name}".replace(" ", "_"), row)))
    return m.ndcg


# ---- same artworks, later months
both = np.flatnonzero(seen)
gain[:] = past
add("same artworks", "Repeat earlier clicks", [top10(past, both)], both, past)
add("same artworks", "RP3beta", [top10(fit_random_walk(both), both, True)], both, past)
add("same artworks", "EASE", [top10(fit_ease(both), both)], both, past)

# ---- new artworks, later months
train, test = TUNING[past[TUNING].any(1)], TEST[future[TEST].any(1)]
labels = np.zeros_like(gain)
labels[train] = past[train]
gain[:] = labels                                    # the clicks of the test artworks are not in memory while training
per = {}
for name, S in {"MostPopular": fit_popular(train), "RecentPopular": fit_popular(train, months=9), "ItemKNN": fit_itemknn(train),
                "EASE": fit_ease(train), "RP3beta": fit_random_walk(train)}.items():
    per[name] = add("new artworks", name, [top10(S, test, name != "EASE")], test, labels)
per["LightGCN"] = add("new artworks", "LightGCN", [top10(fit_lightgcn(train, seed=s), test, True) for s in SEEDS], test, labels)
per["Project"] = add("new artworks", "Project model", [top10(project_scores(train) + fill_scores(train), test)], test, labels)
per["Main"] = add("new artworks", "Main", [top10(fit_main(test, train, s)[0], test) for s in SEEDS], test, labels)
t = pd.DataFrame(rows)
t.to_csv(track.OUT / "time_split.csv", index=False)
print(t.round(3).to_string(index=False))
for other in ("RP3beta", "Project"):
    d = per["Main"] - per[other]
    lo, hi = bootstrap(d)
    r = track.log(f"time_test_{other}", dict(difference=d.mean(), ci_low=lo, ci_high=hi, p=sign_flip_p(d)))
    print(f"Main - {other}: {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}], p = {sign_flip_p(d):.4f}, run {r}")
track.log("time_repetition", dict(share_already_clicked=(past[seen] > 0)[pairs].mean(), artworks=seen.sum()))
