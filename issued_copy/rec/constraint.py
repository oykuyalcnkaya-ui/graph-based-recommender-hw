"""Task 5: enforce one business constraint by re-ranking, and sweep its strength.

The real constraint arrives at CP1. Two general forms cover the usual cases:
  min_group : at least m of the 10 items come from a protected set (long tail, a provider, a category)
  max_per   : at most c items per category or provider
"""
import numpy as np
import pandas as pd

from . import metrics as M


def rerank(cand, score, kind, level, group, k=10):
    """Best-scoring list of k items that satisfies the constraint, per user.

    Both forms are quota constraints on a sorted list, so the greedy pass is optimal
    for the summed score. If too few eligible items exist, the best others fill the list.
    """
    out = np.empty((len(cand), k), dtype=cand.dtype)
    for r in range(len(cand)):
        c = cand[r][np.argsort(-score[r], kind="stable")]
        g = group[c]
        if kind == "min_group":
            need = np.flatnonzero(g)[:level]
            rest = np.setdiff1d(np.arange(len(c)), need)[:k - len(need)]
            pick = np.sort(np.r_[need, rest])
        elif kind == "max_per":
            used, pick = {}, []
            for j, x in enumerate(g):
                if used.get(x, 0) < level:
                    used[x] = used.get(x, 0) + 1
                    pick.append(j)
                    if len(pick) == k:
                        break
            if len(pick) < k:
                pick = sorted(pick + [j for j in range(len(c)) if j not in set(pick)][:k - len(pick)])
        else:
            raise ValueError(kind)
        out[r] = c[pick]
    return out


def sweep(b, model, kind, levels, group, stage="test"):
    """Accuracy and achieved constraint at each level, each compared with the unconstrained list."""
    users = b.eval_users[stage]
    cand, z = model.parts(users, b.ctx[stage].X[users])
    s = model.combine(z)
    free = np.take_along_axis(cand, np.argsort(-s, axis=1, kind="stable")[:, :10], 1)
    base, _ = b.evaluate(None, stage, rec=free)
    rows, lists = [], {}
    for v in [None, *levels]:
        rec = free if v is None else rerank(cand, s, kind, v, group)
        pu, m = b.evaluate(None, stage, rec=rec)
        if kind == "min_group":
            ach = group[rec].mean()
            ok = 1.0 if v is None else (group[rec].sum(1) >= v).mean()
        else:
            worst = np.array([np.bincount(group[r]).max() for r in rec])
            ach, ok = worst.mean(), 1.0 if v is None else (worst <= v).mean()
        _, lo, hi = M.boot_ci(pu.ndcg)
        rows.append(dict(level="none" if v is None else v, achieved=ach, lists_satisfying=ok, ndcg_lo=lo, ndcg_hi=hi, **m,
                         **{f"vs_none_{k}": x for k, x in M.paired(pu.ndcg, base.ndcg).items()}))
        lists[v] = rec
    return pd.DataFrame(rows), lists


def choose(table, max_loss=0.05):
    """Levels must run from loosest to strictest. Returns the strictest whose NDCG loss, at the pessimistic end of its interval, stays under max_loss."""
    t = table[table.level != "none"].copy()
    ref = table.ndcg.iloc[0]
    ok = t[-t.vs_none_lo <= max_loss * ref]
    return None if ok.empty else ok.iloc[-1].level
