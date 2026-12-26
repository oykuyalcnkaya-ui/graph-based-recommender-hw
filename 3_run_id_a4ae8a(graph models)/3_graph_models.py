"""3. Graph models: the artwork-card graph, random walk, LightGCN depth and artwork groups."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
import networkx as nx

from common import *  # noqa: E402

G = nx.Graph([(f"a{a}", f"c{c}") for a, c in np.argwhere(own)])
print(f"Graph: {G.number_of_edges():,} links, {nx.number_connected_components(G)} components, "
      f"max core {max(nx.core_number(G).values())}")

score = lambda S: evaluate(top10(S, TEST, True), TEST).ndcg.to_numpy()
walk = score(fit_random_walk(TUNING))
gcn = np.mean([score(fit_lightgcn(TUNING, seed=s)) for s in (2026, 2027, 2028)], 0)
print(f"NDCG@10: random walk {walk.mean():.3f}, LightGCN {gcn.mean():.3f} (3 seeds)")

print("\nLightGCN by depth (2 seeds):")
for layers in (1, 2, 3, 4, 6):
    print(f"  {layers} layers: {np.mean([score(fit_lightgcn(TUNING, layers=layers, seed=s)).mean() for s in (2026, 2027)]):.3f}")

print("\nBy number of linked cards:")
n = own[TEST].sum(1)
group = np.digitize(n, np.percentile(n, [33.3, 66.7]), right=True)
for g in range(3):
    k = group == g
    print(f"  {n[k].min()}-{n[k].max()} cards ({k.sum()} artworks): random walk {walk[k].mean():.3f}, LightGCN {gcn[k].mean():.3f}")
