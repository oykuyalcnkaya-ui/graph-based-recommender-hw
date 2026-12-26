"""10. Graph: structure, LightGCN depth and which artworks gain."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import networkx as nx  # noqa: E402

import track  # noqa: E402
from main_model import *  # noqa: E402

G = nx.Graph([(f"a{a}", f"c{c}") for a, c in np.argwhere(own)])
core, parts = nx.core_number(G), nx.community.louvain_communities(G, seed=SEED)
da, dc = own.sum(1), own.sum(0)
stats = dict(edges=G.number_of_edges(), artworks=nA, cards=int((dc > 0).sum()), components=nx.number_connected_components(G),
             largest_component=max(map(len, nx.connected_components(G))), max_core=max(core.values()),
             nodes_in_max_core=sum(v == max(core.values()) for v in core.values()), communities=len(parts),
             modularity=nx.community.modularity(G, parts), artwork_degree_mean=da.mean(), artwork_degree_max=da.max(),
             card_degree_median=np.median(dc[dc > 0]), card_degree_max=dc.max(), cards_with_one_link=(dc == 1).mean(),
             share_of_links_top_1pct=np.sort(dc)[::-1][: nC // 100].sum() / dc.sum())
print("Graph, run", track.log("graph_stats", stats))
print(pd.Series(stats).round(3).to_string())
big = np.argsort(-dc)[:5]
print("Biggest cards:", ", ".join(f"{card_name[c]} ({dc[c]})" for c in big))

ndcg = lambda S, rows=TEST: evaluate(top10(S, rows, True), rows).ndcg.to_numpy()
seeds = SEEDS[:2]
depth = {n: [ndcg(fit_lightgcn(TUNING, layers=n, seed=s)).mean() for s in seeds] for n in (1, 2, 3, 4, 6)}
r = track.log("graph_depth", {f"layers_{n}": np.mean(v) for n, v in depth.items()})
pd.DataFrame([(n, *v) for n, v in depth.items()], columns=["layers", *seeds]).to_csv(track.OUT / "depth.csv", index=False)
print("\nLightGCN depth:", {n: round(float(np.mean(v)), 3) for n, v in depth.items()}, "run", r)

# ---- which artworks gain from graph models, compared with ItemKNN (no graph propagation) and with popularity
main = np.load(track.OUT / f"scores_{SEED}.npz")["main"]
per = {"MostPopular": ndcg(fit_popular(TUNING)), "ItemKNN": ndcg(fit_itemknn(TUNING)), "RP3beta": ndcg(fit_random_walk(TUNING)),
       "LightGCN": np.mean([ndcg(fit_lightgcn(TUNING, seed=s)) for s in seeds], 0), "Main": evaluate(top10(main, TEST), TEST).ndcg.to_numpy()}
group = np.digitize(da[TEST], [11, 15])
rows = []
for g, name in enumerate(("4-10 cards", "11-14 cards", "15-25 cards")):
    k = group == g
    lo, hi = bootstrap((per["RP3beta"] - per["ItemKNN"])[k])
    rows.append(dict(group=name, artworks=k.sum(), **{m: v[k].mean() for m, v in per.items()}, walk_gain_low=lo, walk_gain_high=hi))
t = pd.DataFrame(rows)
t.to_csv(track.OUT / "graph_groups.csv", index=False)
r = track.log("graph_groups", {f"{x.group}_{m}".replace(" ", "_"): getattr(x, m) for x in t.itertuples() for m in per})
print(f"\nBy number of linked cards, run {r}\n{t.round(3).to_string(index=False)}")
