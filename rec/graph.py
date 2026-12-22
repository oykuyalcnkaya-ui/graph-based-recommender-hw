"""Task 3: graph description and the three graph experiments."""
import networkx as nx
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from . import metrics as M
from .models import CLASSIC
from .neural import LightGCN


def describe(X, item_cat, seed=0):
    """Degrees, components, k-cores and Louvain communities of the user-item graph."""
    nu, ni = X.shape
    A = sp.bmat([[None, X], [X.T, None]]).tocsr()
    du, di = np.diff(X.indptr), np.asarray((X > 0).sum(0)).ravel()
    n_comp, lab = connected_components(A, directed=False)
    size = np.bincount(lab)
    row = {"users": nu, "items": ni, "edges": X.nnz, "density": X.nnz / nu / ni,
           "user_degree_mean": du.mean(), "user_degree_median": np.median(du), "user_degree_max": du.max(),
           "users_with_degree_1": (du == 1).mean(), "item_degree_mean": di.mean(), "item_degree_median": np.median(di),
           "item_degree_max": di.max(), "items_with_degree_0": int((di == 0).sum()),
           "top_1pct_items_edge_share": np.sort(di)[::-1][:max(1, ni // 100)].sum() / X.nnz,
           "components": n_comp, "isolated_nodes": int((size == 1).sum()), "largest_component_share": size.max() / size.sum()}
    G = nx.from_scipy_sparse_array(A)
    core = np.array([v for _, v in sorted(nx.core_number(G).items())])
    cores = pd.DataFrame([(k, int((core[:nu] >= k).sum()), int((core[nu:] >= k).sum())) for k in range(1, core.max() + 1)],
                         columns=["k", "users", "items"])
    comm = nx.community.louvain_communities(G, seed=seed)
    comm = sorted((c for c in comm if len(c) > 1), key=len, reverse=True)
    row["max_core"], row["communities"] = int(core.max()), len(comm)
    row["modularity"] = nx.community.modularity(G.subgraph(set().union(*comm)), comm)
    ctab = []
    for n, c in enumerate(comm[:15]):
        its = [x - nu for x in c if x >= nu]
        top = pd.Series(item_cat[its]).value_counts(normalize=True)
        ctab.append((n, len(c) - len(its), len(its), top.index[0] if len(top) else "", top.iloc[0] if len(top) else 0))
    return row, cores, pd.DataFrame(ctab, columns=["community", "users", "items", "top_category", "top_category_share"])


def layer_experiment(b, params, layers, seeds):
    """Refit LightGCN at each depth; report accuracy next to how alike the embeddings become."""
    rows = []
    for L in layers:
        for s in seeds:
            m = LightGCN(**{**params, "layers": L, "seed": s}).fit(b.ctx["test"])
            _, e = b.evaluate(m, "test")
            rows.append(dict(layers=L, seed=s, smoothness=m.smoothness(), fit_s=m.train_seconds, **e))
    return pd.DataFrame(rows)


def who_gains(b, per_user, graph_models, base, n_groups=4):
    """Paired difference graph model minus baseline, by history length and by target popularity."""
    u = b.eval_users["test"]
    deg = np.diff(b.ctx["test"].X.indptr)[u]
    pop = np.asarray(b.ctx["test"].X.sum(0)).ravel()
    tpop = np.array([np.mean(pop[b.tgt["test"][x]]) for x in u])
    groups = {"history length": pd.cut(deg, [0, 1, 4, 14, np.inf], labels=["1", "2-4", "5-14", "15+"]),
              "target popularity": pd.qcut(pd.Series(tpop).rank(method="first"), n_groups, labels=[f"Q{q + 1}" for q in range(n_groups)])}
    rows = []
    for g, lab in groups.items():
        lab = np.asarray(lab.astype(str))
        for v in pd.unique(lab):
            for m in graph_models:
                k = lab == v
                if k.sum() >= 5:
                    rows.append(dict(grouping=g, group=v, users=int(k.sum()), model=m,
                                     **M.paired(per_user[m].values[k], per_user[base].values[k])))
    out = pd.DataFrame(rows)
    out["p_holm"] = M.holm(out.p_perm)
    return out.sort_values(["grouping", "group", "model"])


def without_flagged(split, flagged_users, make_bench, params, names, seed=0):
    """Drop flagged users from the training history, refit, and compare on the same clean test users."""
    import copy
    bad = np.flatnonzero(np.isin(split.users, list(flagged_users)))
    clean = copy.copy(split)
    for part in ("train", "val", "test"):
        d = getattr(split, part)
        setattr(clean, part, d[~d.u.isin(bad)].reset_index(drop=True))
    b0, b1 = make_bench(split), make_bench(clean)
    keep = np.array([u for u in b0.eval_users["test"] if u in b1.tgt["test"]])
    rows = []
    for n in names:
        res = []
        for b in (b0, b1):
            m = LightGCN(**{**params[n], "seed": seed}) if n == "LightGCN" else CLASSIC[n](**params[n])
            r = b.rec(m.fit(b.ctx["test"]), "test", keep)
            res.append((r, M.per_user(r, keep, b0.tgt["test"]).ndcg.values))
        overlap = np.mean([len(set(x) & set(y)) / len(x) for x, y in zip(res[0][0], res[1][0])])
        rows.append(dict(model=n, users=len(keep), ndcg_all=res[0][1].mean(), ndcg_clean=res[1][1].mean(),
                         top10_overlap=overlap, **M.paired(res[1][1], res[0][1])))
    return pd.DataFrame(rows)
