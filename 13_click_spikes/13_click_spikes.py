"""13. Forensics: artworks with a sudden jump in clicks. Which they are, and whether they change the results."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

TIMES, LEAST = 5, 100          # a jump: the best month has 5 times the clicks of a usual (median) month, and at least 100
month = clicks.sum(2)          # clicks per month and artwork
usual = np.median(month, 0)
top = month.max(0)
spike = (top >= TIMES * np.maximum(usual, 1)) & (top >= LEAST)
label = cards.drop_duplicates("artwork_qid").set_index("artwork_qid").artwork_label
names = pd.period_range("2025-12", periods=12, freq="M")
found = pd.DataFrame([dict(artwork_qid=artworks[a], artwork=label[artworks[a]], month=str(names[month[:, a].argmax()]), clicks=int(top[a]),
                           usual_month=usual[a], half="test" if a in set(TEST) else "tuning") for a in np.flatnonzero(spike)])
found = found.sort_values("clicks", ascending=False)
found.to_csv(track.OUT / "click_spikes.csv", index=False)
print(f"{spike.sum()} artworks with a jump\n{found.to_string(index=False)}")

# ---- does it change the order of the cards? Labels again, with the clicks of the jump month set to a usual month
fair = clicks.copy()
for a in np.flatnonzero(spike):
    m = month[:, a].argmax()
    fair[m, a] = np.median(clicks[:, a], 0)
main = np.mean([np.load(track.OUT / f"scores_{s}.npz")["main"] for s in SEEDS], 0) if not SMOKE else np.load(track.OUT / f"scores_{SEED}.npz")["main"]
test_spike = TEST[spike[TEST]]
lists = top10(main, test_spike)
fair_gain = np.log2(1 + fair[:, test_spike].sum(0))
keep = (fair_gain > 0).any(1)               # the others have no clicks left
before = evaluate(lists, test_spike).ndcg[keep].mean()
best = -np.sort(-fair_gain, 1)[:, :K]
after = ((np.take_along_axis(fair_gain, lists, 1) * DISC).sum(1)[keep] / (best * DISC).sum(1)[keep]).mean()

# ---- does it change the models? Train without these artworks, test on the others
clean_test, clean_train = TEST[~spike[TEST]], TUNING[~spike[TUNING]]
links = own & ~spike[:, None]
ndcg = lambda S: evaluate(top10(S, clean_test, True), clean_test).ndcg.to_numpy()
rows = []
for name, fit in {"RP3beta": lambda tr, L: [fit_random_walk(tr, links=L)],
                  "LightGCN": lambda tr, L: [fit_lightgcn(tr, seed=s, links=L) for s in SEEDS[:2]]}.items():
    a = np.mean([ndcg(S) for S in fit(TUNING, own)], 0)
    b = np.mean([ndcg(S) for S in fit(clean_train, links)], 0)
    lo, hi = bootstrap(b - a)
    row = dict(all_artworks=a.mean(), without_spikes=b.mean(), change=(b - a).mean(), ci_low=lo, ci_high=hi, p=sign_flip_p(b - a))
    rows.append(dict(model=name, **row, run=track.log(f"spikes_{name}", dict(row, tested=len(clean_test)))))
t = pd.DataFrame(rows)
t.to_csv(track.OUT / "without_spikes.csv", index=False)
print(f"\nTrained without them, tested on {len(clean_test)} others\n{t.round(4).to_string(index=False)}")
r = track.log("click_spikes", dict(artworks=spike.sum(), in_test=len(test_spike), share_of_clicks=month[:, spike].sum() / month.sum(),
                                   ndcg_real_clicks=before, ndcg_usual_month=after, compared=keep.sum()), dict(times=TIMES, least=LEAST))
print(f"\nMain model on {keep.sum()} test artworks with a jump: {before:.3f}; {after:.3f} when the jump month is set to a usual month. run {r}")
