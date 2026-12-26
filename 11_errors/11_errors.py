"""11. Where the main model is wrong: by artwork group and by card group (mean of the seeds)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

lists = [top10(np.load(track.OUT / f"scores_{s}.npz")["main"], TEST) for s in SEEDS]
ndcg = np.mean([evaluate(x, TEST).ndcg for x in lists], 0)
found = np.mean([[np.isin(np.arange(nC), r) for r in x] for x in lists], 0)
rel, linked = gain[TEST] > 0, own[TEST]
volume = clicks[:, TEST].sum((0, 2))
volume[~np.isclose(np.log2(1 + clicks[:, TEST].sum(0)), gain[TEST], atol=0.01).all(1)] = 0   # labelled by link order
rows = []


def artworks_group(kind, name, k):
    lo, hi = bootstrap(ndcg[k])
    rows.append(dict(part="artworks", kind=kind, group=name, n=k.sum(), value=ndcg[k].mean(), ci_low=lo, ci_high=hi))


def cards_group(kind, name, k):
    rows.append(dict(part="cards", kind=kind, group=name, n=(rel & k).sum(), value=found[rel & k].mean()))


artworks_group("label", "reader clicks", volume > 0)
artworks_group("label", "article links only", volume == 0)
cut = np.median(volume[volume > 0])
artworks_group("readers", f"up to {cut:.0f} clicks", (volume > 0) & (volume <= cut))
artworks_group("readers", f"over {cut:.0f} clicks", volume > cut)
artworks_group("missing links", "all relevant cards linked", ~(rel & ~linked).any(1))
artworks_group("missing links", "some relevant card not linked", (rel & ~linked).any(1))
cards_group("link", "linked", linked)
cards_group("link", "not linked", ~linked)
for i, name in enumerate(type_names):
    cards_group("type", name, type_of[TEST] == i)
    cards_group("linked type", name, linked & (type_of[TEST] == i))      # only here the type is certain, not the card's usual type
d = own.sum(0)
for name, k in {"1-3 artworks": d <= 3, "4-20 artworks": (d > 3) & (d <= 20), "over 20 artworks": d > 20}.items():
    cards_group("card links", name, np.tile(k, (len(TEST), 1)))
t = pd.DataFrame(rows)
t.to_csv(track.OUT / "errors.csv", index=False)
influence = rel & linked & (type_of[TEST] == type_names.index("CulturalInfluence"))
some = influence.any(1)
share = (found * influence).sum(1)[some] / influence.sum(1)[some]            # per artwork
project = top10(final_scores() + fill_scores(), TEST)                       # our own model, for comparison
hit = np.array([np.isin(np.arange(nC), x) for x in project])
r = track.log("errors", {**{f"{x.kind}_{x.group}".replace(" ", "_").replace("-", "_"): x.value for x in t.itertuples()},
                         "influence_artworks": some.sum(), "influence_all_found": (share > 0.99).sum(), "influence_none_found": (share < 0.01).sum(),
                         "clicks_not_linked": clicks[:, TEST].sum(0)[rel & ~linked].sum() / clicks[:, TEST].sum(0)[rel].sum(),
                         "project_model_linked": hit[rel & linked].mean(), "project_model_not_linked": hit[rel & ~linked].mean()})
print(f"run {r}; value = NDCG@10 for artworks, share of relevant cards found for cards\n{t.round(3).to_string(index=False)}")
worst = np.argsort(ndcg)[:8]
label = cards.drop_duplicates("artwork_qid").set_index("artwork_qid").artwork_label
print("\nLowest scores:")
for i in worst:
    a = TEST[i]
    miss = [card_name[c] for c in np.flatnonzero(rel[i] & (found[i] < 0.5))[:3]]
    print(f"  {label[artworks[a]]} ({artworks[a]}): {ndcg[i]:.2f}, missed {', '.join(miss)}")
