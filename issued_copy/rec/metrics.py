"""Full-catalogue ranking metrics, bootstrap intervals and paired tests."""
import numpy as np
import pandas as pd
from scipy import stats

K = 10


def topk(scores, seen, k=K):
    """Top-k over the whole catalogue with the user's seen items removed."""
    scores = np.array(scores, dtype=np.float32, copy=True)
    r, c = seen.nonzero()
    scores[r, c] = -np.inf
    k = min(k, scores.shape[1])
    part = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, part, 1), axis=1, kind="stable")
    return np.take_along_axis(part, order, 1)


def per_user(rec, users, targets, k=K):
    disc = 1 / np.log2(np.arange(2, k + 2))
    rows = []
    for u, r in zip(users, rec):
        t = targets[u]
        hit = np.isin(r[:k], t)
        first = np.flatnonzero(hit)
        rows.append((hit.sum() / len(t), (hit * disc[:len(hit)]).sum() / disc[:min(len(t), k)].sum(),
                     1 / (first[0] + 1) if len(first) else 0.0))
    return pd.DataFrame(rows, columns=["recall", "ndcg", "mrr"], index=users)


def coverage(rec, n_items):
    return len(np.unique(rec)) / n_items


def diversity(rec, item_cat):
    """Mean share of item pairs in a list that differ in category."""
    c = item_cat[rec]
    k = c.shape[1]
    same = (c[:, :, None] == c[:, None, :]).sum((1, 2)) - k
    return float(1 - (same / (k * (k - 1))).mean())


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return x.mean(), *np.percentile(m, [2.5, 97.5])


def paired(a, b, n=5000, seed=0):
    """Mean difference a-b with bootstrap CI, sign-flip p and Wilcoxon p."""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    mean, lo, hi = boot_ci(d, seed=seed)
    nz = d[d != 0]
    if not len(nz):
        return dict(diff=0.0, lo=0.0, hi=0.0, p_perm=1.0, p_wilcoxon=1.0)
    null = np.array([(nz * rng.choice([-1, 1], len(nz))).sum() for _ in range(n)]) / len(d)
    p = (1 + (np.abs(null) >= abs(mean) - 1e-12).sum()) / (n + 1)
    return dict(diff=mean, lo=lo, hi=hi, p_perm=p, p_wilcoxon=float(stats.wilcoxon(nz).pvalue))


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1)
    return out
