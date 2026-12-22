"""Task 4: detectors for deliberate modifications. They use only the issued files.

Each detector returns rows (kind, entity, id, score, evidence). Thresholds are set by
extreme-tail rules on the data itself, and scripts/selftest_forensics.py measures how
often each one is right on modifications planted by us.
"""
import re

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy import stats
from scipy.sparse.csgraph import connected_components

from .data import DAY

COLS = ["kind", "entity", "id", "score", "evidence"]


def _f(rows):
    return pd.DataFrame(rows, columns=COLS)


def duplicate_rows(d, items):
    """Same user, item and second more than once."""
    g = d.groupby(["user_id", "item_id", "ts"]).size()
    g = g[g > 1].reset_index(name="n")
    u = g.groupby("user_id").agg(rows=("n", "sum"), keys=("n", "size"))
    return _f([("duplicate_rows", "user", k, r.rows - r["keys"], f"{r.rows - r['keys']} extra copies over {r['keys']} user-item-second keys")
               for k, r in u.iterrows()])


def regular_clock(d, items, min_n=8):
    """Users whose gaps between events are far too even, or whose times sit on round values."""
    rows = []
    for u, g in d.sort_values("ts").groupby("user_id"):
        t = g.ts.values
        if len(t) < min_n:
            continue
        gap = np.diff(np.unique(t))
        if len(gap) >= min_n - 1:
            mid = np.median(gap)
            near = (np.abs(gap - mid) <= 0.1 * mid).mean() if mid > 5 else 0
            if near >= 0.7:
                rows.append(("regular_clock", "user", u, near, f"{near:.0%} of {len(gap)} gaps within 10% of {mid:.0f}s"))
        z = (t % 60 == 0).mean()
        if stats.binom.sf((t % 60 == 0).sum() - 1, len(t), 1 / 60) < 1e-8:
            rows.append(("rounded_time", "user", u, z, f"{z:.0%} of {len(t)} events fall on a full minute (1.7% expected)"))
    return _f(rows)


def bursts(d, items, window=3600):
    """Users with an extreme number of distinct items inside one hour."""
    peak = {}
    for u, g in d.sort_values("ts").groupby("user_id"):
        t, it = g.ts.values, g.item_id.values
        if len(t) < 10:
            continue
        j = np.searchsorted(t, t + window)
        best = int(np.argmax(j - np.arange(len(t))))
        peak[u] = len(set(it[best:j[best]]))
    s = pd.Series(peak, dtype=float)
    if s.empty:
        return _f([])
    x = np.log1p(s)
    z = (x - x.median()) / (1.4826 * (x - x.median()).abs().median() + 0.15)
    return _f([("burst_user", "user", u, z[u], f"{int(s[u])} distinct items in one hour (median active user {s.median():.0f})")
               for u in s.index[(z > 4) & (s >= 15)]])


def coordinated_users(d, items, min_common=4, jac=0.6):
    """Groups of users with nearly the same item set: cloned profiles or a pushing ring."""
    p = d[["user_id", "item_id"]].drop_duplicates()
    uc, ui = pd.factorize(p.user_id)
    ic, _ = pd.factorize(p.item_id)
    X = sp.csr_matrix((np.ones(len(p)), (uc, ic)))
    n = np.asarray(X.sum(1)).ravel()
    keep = np.flatnonzero(n >= min_common)
    X, n = X[keep], n[keep]
    C = sp.triu(X @ X.T, 1).tocoo()
    j = C.data / (n[C.row] + n[C.col] - C.data)
    ok = (C.data >= min_common) & (j >= jac)
    if not ok.any():
        return _f([])
    A = sp.csr_matrix((np.ones(ok.sum()), (C.row[ok], C.col[ok])), shape=(len(keep),) * 2)
    _, lab = connected_components(A, directed=False)
    best = np.zeros(len(keep))
    np.maximum.at(best, C.row[ok], j[ok])
    np.maximum.at(best, C.col[ok], j[ok])
    size = np.bincount(lab)
    return _f([("coordinated_users", "user", ui[keep[k]], best[k] * size[lab[k]],
                f"group {lab[k]} of {size[lab[k]]} users, best Jaccard {best[k]:.2f} on {int(n[k])} items")
               for k in np.flatnonzero(size[lab] > 1)])


def item_spikes(d, items, alpha=1e-6):
    """Days when an item draws far more distinct users than its own rate and the site's volume explain."""
    x = d.assign(day=d.ts // DAY).drop_duplicates(["user_id", "item_id", "day"])
    day_tot = x.groupby("day").size()
    share = day_tot / day_tot.sum()
    n = x.groupby("item_id").size()
    c = x.groupby(["item_id", "day"]).size().reset_index(name="n")
    first = x.groupby("user_id").day.agg(["min", "max", "size"])
    c = c[c.n >= 5]
    lam = np.maximum((c.item_id.map(n) - c.n) * c.day.map(share), 0.2)
    # negative binomial tail: real items are burstier than Poisson
    r = 1.0
    c["p"] = stats.nbinom.sf(c.n - 1, r, r / (r + lam))
    c["pp"] = stats.poisson.sf(c.n - 1, lam)
    rows = []
    for t in c[(c.pp < alpha)].itertuples():
        us = x[(x.item_id == t.item_id) & (x.day == t.day)].user_id
        f = first.loc[us]
        thin = ((f["max"] - f["min"]) <= 3).mean()
        if thin < 0.5:  # a news spike brings back regular users; a planted one brings throwaway accounts
            continue
        rows.append(("item_spike", "item", t.item_id, -np.log10(max(t.pp, 1e-300)) * thin,
                     f"{t.n} users on {pd.to_datetime(t.day * DAY, unit='s').date()}, about {lam[t.Index]:.1f} expected; "
                     f"{thin:.0%} of them active 3 days or fewer in total"))
    r = _f(rows)
    return r.sort_values("score", ascending=False).drop_duplicates("id") if len(r) else r


def volume_gaps(d, items):
    """Days with far fewer events than the same weekday normally has."""
    day = d.ts // DAY
    full = pd.Series(0, index=range(int(day.min()), int(day.max()) + 1)).add(day.value_counts(), fill_value=0)
    wk = pd.Series(full.index % 7, index=full.index)
    med = full.groupby(wk).transform("median")
    low = full[full < 0.35 * med]
    low = low[(low.index != full.index[0]) & (low.index != full.index[-1])]
    return _f([("volume_gap", "day", str(pd.to_datetime(k * DAY, unit="s").date()), 1 - v / med[k],
                f"{int(v)} events against a weekday median of {med[k]:.0f}") for k, v in low.items()])


def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def item_twins(d, items):
    """One item split over two ids: same title, or unknown ids."""
    rows = []
    if "title" in items:
        t = items.assign(k=items.title.map(_norm))
        for k, g in t[t.k != ""].groupby("k"):
            if len(g) > 1:
                rows += [("item_twin", "item", i, len(g), f"title '{k}' is shared by {len(g)} ids") for i in g.item_id]
    for i in sorted(set(d.item_id) - set(items.item_id)):
        rows.append(("unknown_item", "item", i, 1, "interacted with but missing from items.csv"))
    dup = items.item_id[items.item_id.duplicated()].unique()
    rows += [("duplicate_item_row", "item", i, 1, "item_id appears twice in items.csv") for i in dup]
    return _f(rows)


def category_mismatch(d, items, min_users=8, k=20):
    """Items whose co-interaction neighbours almost never share their category."""
    if "category" not in items:
        return _f([])
    p = d[["user_id", "item_id"]].drop_duplicates()
    uc, _ = pd.factorize(p.user_id)
    ic, ii = pd.factorize(p.item_id)
    X = sp.csr_matrix((np.ones(len(p)), (uc, ic)))
    n = np.asarray(X.sum(0)).ravel()
    w = 1 / np.log1p(np.asarray(X.sum(1)).ravel())
    S = (X.T @ sp.diags(w) @ X).toarray() / np.sqrt(np.outer(n, n))
    np.fill_diagonal(S, 0)
    cat = items.drop_duplicates("item_id").set_index("item_id").category.reindex(ii).fillna("?").values.astype(str)
    prior = pd.Series(cat).value_counts(normalize=True)
    rows = []
    for j in np.flatnonzero(n >= min_users):
        nb = np.argsort(-S[:, j])[:k]
        w = S[nb, j]
        if (w > 0).sum() < k // 2:
            continue
        v = pd.Series(w).groupby(cat[nb]).sum() / w.sum()
        lift = v / prior.reindex(v.index)
        own, top = lift.get(cat[j], 0), lift.idxmax()
        if own < 0.25 and v[top] > 0.5 and lift[top] > 2 and top != cat[j]:
            rows.append(("category_mismatch", "item", ii[j], v[top], f"labelled {cat[j]}, but {v[top]:.0%} of its {k} nearest items are {top}"))
    return _f(rows)


DETECTORS = [duplicate_rows, regular_clock, bursts, coordinated_users, item_spikes, volume_gaps, item_twins, category_mismatch]


def run(d, items):
    r = pd.concat([f(d, items) for f in DETECTORS], ignore_index=True)
    return r.sort_values(["kind", "score"], ascending=[True, False]).reset_index(drop=True)


def flagged_users(r):
    return sorted(set(r[r.entity == "user"].id))
