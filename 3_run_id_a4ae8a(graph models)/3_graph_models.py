"""3. Graph models: the artwork-card graph, random walk, LightGCN depth, artwork groups and wrong cards put back."""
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

removed = pd.read_csv(HERE / "data" / "removed_cards.csv")
removed = removed[removed.artwork_qid.isin(A) & removed.context_qid.isin(C)]
old = own.copy()
old[removed.artwork_qid.map(A), removed.context_qid.map(C)] = True


def score_old(S):
    """Same ranking rule as top10(linked_first=True), but with the old, wrong links."""
    s = S[TEST].astype(float) + np.random.default_rng(0).random((len(TEST), nC)) * 1e-9
    s = (s - s.min(1, keepdims=True)) / (np.ptp(s, 1)[:, None] + 1e-12) + 10 * old[TEST]
    s[~clickable[TEST]] = -1e9
    return evaluate(np.argsort(-s, 1)[:, :K], TEST).ndcg.mean()


print(f"\nWith the removed cards put back ({len(removed):,} of 4,766 are still in the catalogue): random walk {score_old(fit_random_walk(TUNING, links=old)):.3f}, "
      f"LightGCN {score_old(fit_lightgcn(TUNING, links=old)):.3f}")
