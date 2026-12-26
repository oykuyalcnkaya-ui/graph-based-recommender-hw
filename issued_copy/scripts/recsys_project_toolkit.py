"""Standard toolkit for the recommender-systems course project.
Every team builds its data card, splits its data and computes its metrics with these
functions, so that projects on different datasets are measured in exactly the same
way.
Requires numpy, pandas and scipy. Interactions are a DataFrame with columns user,
item (contiguous integer ids starting at 0) and, where available, ts (a sortable
timestamp).
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def gini(counts):
    """Gini index of non-negative counts: 0 = perfectly even, close to 1 = concentrated."""
    x = np.sort(np.asarray(counts, dtype=float))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    return float(((2 * np.arange(1, n + 1) - n - 1) * x).sum() / (n * x.sum()))


def data_card(df):
    """Statistics for the Data cards tab, computed on the final (preprocessed) data."""
    n_users, n_items, n = df["user"].nunique(), df["item"].nunique(), len(df)
    per_user = df.groupby("user").size()
    pop = df.groupby("item").size()
    head = pop.sort_values(ascending=False).head(max(1, round(0.2 * n_items))).sum()
    card = {
        "users": n_users,
        "items": n_items,
        "interactions": n,
        "density_pct": 100 * n / (n_users * n_items),
        "mean_per_user": per_user.mean(),
        "median_per_user": per_user.median(),
        "item_gini": gini(pop.to_numpy()),
        "top20_share_pct": 100 * head / n,
    }
    card = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in card.items()}
    if "ts" in df:
        card["time_start"], card["time_end"] = df["ts"].min(), df["ts"].max()
    return card


def k_core(df, k=5):
    """Repeatedly drop users and items with fewer than k interactions until none are left."""
    while True:
        enough_u = df.groupby("user")["item"].transform("size") >= k
        enough_i = df.groupby("item")["user"].transform("size") >= k
        keep = enough_u & enough_i
        if keep.all():
            return df
        df = df[keep]


def reindex(df):
    """Map user and item ids to contiguous integers 0..n-1. Returns the data and both maps."""
    df = df.copy()
    df["user"], user_ids = pd.factorize(df["user"])
    df["item"], item_ids = pd.factorize(df["item"])
    return df, user_ids, item_ids


def _drop_unknown(part, known, report, name):
    """Keep only users and items that appear in `known`; record the share dropped."""
    keep = part["user"].isin(set(known["user"])) & part["item"].isin(set(known["item"]))
    report[f"{name}_dropped_pct"] = float(100 * (1 - keep.mean())) if len(part) else 0.0
    return part[keep]


def temporal_split(df, valid_frac=0.1, test_frac=0.1):
    """Default protocol: one global time cut for validation and one for test.
    Validation keeps users and items seen in train; test keeps those seen in train + valid,
    because the final model is retrained on train + valid before testing."""
    t1, t2 = df["ts"].quantile([1 - valid_frac - test_frac, 1 - test_frac])
    train = df[df["ts"] < t1]
    valid = df[(df["ts"] >= t1) & (df["ts"] < t2)]
    test = df[df["ts"] >= t2]
    report = {}
    valid = _drop_unknown(valid, train, report, "valid")
    test = _drop_unknown(test, pd.concat([train, valid]), report, "test")
    return train, valid, test, report


def random_split(df, valid_frac=0.1, test_frac=0.1, seed=2026):
    """Fallback for data without timestamps: each interaction goes to test, validation
    or train at random (fixed seed). Justify this choice in the report."""
    r = np.random.default_rng(seed).random(len(df))
    test = df[r < test_frac]
    valid = df[(r >= test_frac) & (r < test_frac + valid_frac)]
    train = df[r >= test_frac + valid_frac]
    report = {}
    valid = _drop_unknown(valid, train, report, "valid")
    test = _drop_unknown(test, pd.concat([train, valid]), report, "test")
    return train, valid, test, report


def leave_last_out(df):
    """Option for sequence models: each user's last interaction is test, the one before
    it validation. Users with fewer than 3 interactions stay entirely in train."""
    df = df.sort_values(["user", "ts"], kind="stable")
    pos_from_end = df.groupby("user").cumcount(ascending=False)
    enough = df.groupby("user")["item"].transform("size") >= 3
    train = df[(pos_from_end >= 2) | ~enough]
    valid = df[(pos_from_end == 1) & enough]
    test = df[(pos_from_end == 0) & enough]
    report = {}
    valid = _drop_unknown(valid, train, report, "valid")
    test = _drop_unknown(test, pd.concat([train, valid]), report, "test")
    return train, valid, test, report


def seen_matrix(interactions, n_users, n_items):
    """Sparse boolean user x item matrix of interactions that must not be recommended."""
    u = interactions["user"].to_numpy()
    i = interactions["item"].to_numpy()
    return csr_matrix((np.ones(u.size, dtype=bool), (u, i)), shape=(n_users, n_items))


def top_k(score_fn, users, seen, k=10, batch=256):
    """Ranked top-k item ids per user, never including seen items.
    score_fn(users) must return an array of shape [len(users), n_items]"""
    users = np.asarray(users)
    out = []
    for start in range(0, users.size, batch):
        u = users[start : start + batch]
        scores = np.array(score_fn(u), dtype=np.float64)
        scores[seen[u].toarray()] = -np.inf
        if k < scores.shape[1]:
            idx = np.argpartition(-scores, k, axis=1)[:, :k]
        else:
            idx = np.tile(np.arange(scores.shape[1]), (u.size, 1))
        order = np.argsort(-np.take_along_axis(scores, idx, axis=1), axis=1, kind="stable")
        out.append(np.take_along_axis(idx, order, axis=1)[:, :k])
    return np.vstack(out)


def bootstrap_ci(values, n_boot=1000, seed=2026, alpha=0.05):
    """Percentile bootstrap interval for the mean of per-user values."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(0, n_boot, 100):
        m = min(100, n_boot - b)
        means[b : b + m] = v[rng.integers(0, v.size, size=(m, v.size))].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_difference(per_user_a, per_user_b, metric="ndcg", n_boot=1000, seed=2026):
    """Mean of (model b - model a) over the same users, with a 95% bootstrap interval.
    An interval that excludes 0 means the difference is unlikely to be noise."""
    m = per_user_a[["user", metric]].merge(per_user_b[["user", metric]], on="user", suffixes=("_a", "_b"))
    d = (m[f"{metric}_b"] - m[f"{metric}_a"]).to_numpy()
    lo, hi = bootstrap_ci(d, n_boot, seed)
    return float(d.mean()), lo, hi


def evaluate_lists(recs, users, test, train, n_items, k=10, item_features=None, n_boot=1000, seed=2026):
    """All ranking and beyond-accuracy metrics for the Results tab.
    recs: int array [len(users), >= k], row r ranked items for users[r], seen items removed.
    test: held-out interactions. train: the interactions the model was trained on
    (used for popularity and novelty). item_features: optional [n_items, f] array for ILD.
    Returns (summary dict, per-user DataFrame). Users without test items are skipped."""
    recs = np.asarray(recs)[:, :k]
    relevant = test.groupby("user")["item"].agg(set).to_dict()
    pop = np.bincount(train["item"].to_numpy(), minlength=n_items).astype(float)
    pairs = train[["user", "item"]].drop_duplicates()
    n_train_users = pairs["user"].nunique()
    p_item = (np.bincount(pairs["item"].to_numpy(), minlength=n_items) + 1) / (n_train_users + 1)
    if item_features is not None:
        f = np.asarray(item_features, dtype=float)
        f = f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12)
    discount = 1 / np.log2(np.arange(2, k + 2))
    rows, shown = [], []
    for r, u in enumerate(np.asarray(users)):
        rel = relevant.get(u)
        if not rel:
            continue
        rec = recs[r]
        shown.append(rec)
        hit = np.fromiter((i in rel for i in rec), dtype=bool, count=k)
        n_hit = int(hit.sum())
        ranks = np.flatnonzero(hit) + 1
        ideal = discount[: min(k, len(rel))].sum()
        row = {
            "user": u,
            "precision": n_hit / k,
            "recall": n_hit / len(rel),
            "hr": float(n_hit > 0),
            "mrr": 1 / ranks[0] if n_hit else 0.0,
            "map": (np.arange(1, n_hit + 1) / ranks).sum() / min(k, len(rel)),
            "ndcg": discount[ranks - 1].sum() / ideal,
            "arp": pop[rec].mean(),
            "novelty": float(-np.log2(p_item[rec]).mean()),
        }
        if item_features is not None:
            s = f[rec] @ f[rec].T
            row["ild"] = float((1 - s[np.triu_indices(k, 1)]).mean())
        rows.append(row)
    per_user = pd.DataFrame(rows)
    shown = np.vstack(shown)
    summary = {f"{m}@{k}": float(per_user[m].mean()) for m in per_user.columns if m != "user"}
    summary[f"coverage@{k}"] = float(np.unique(shown).size / n_items)
    summary[f"gini@{k}"] = gini(np.bincount(shown.ravel(), minlength=n_items))
    for m in ("ndcg", "recall"):
        summary[f"{m}@{k}_ci_low"], summary[f"{m}@{k}_ci_high"] = bootstrap_ci(per_user[m], n_boot, seed)
    summary["users_evaluated"] = len(per_user)
    return summary, per_user


def results_row(summary, k=10):
    """Tab-separated values for the Results tab, from the NDCG@K column to the ILD@K column.
    Paste the printed line into that row's NDCG@K cell."""
    if f"ndcg@{k}" not in summary:
        raise KeyError(f"summary has no metrics at K = {k}: pass the k used in evaluate_lists()")
    keys = [
        f"ndcg@{k}",
        f"ndcg@{k}_ci_low",
        f"ndcg@{k}_ci_high",
        f"recall@{k}",
        f"hr@{k}",
        f"mrr@{k}",
        f"map@{k}",
        f"precision@{k}",
        f"coverage@{k}",
        f"gini@{k}",
        f"arp@{k}",
        f"novelty@{k}",
        f"ild@{k}",
    ]
    return "\t".join("" if summary.get(key) is None else f"{summary[key]:.6f}" for key in keys)


def rating_metrics(y_true, y_pred):
    """For explicit ratings only, reported next to the ranking metrics."""
    e = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e)))}


def auc(y, s):
    """Probability that a random positive outscores a random negative (ties count half)."""
    y = np.asarray(y, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = pd.Series(np.asarray(s, float)).rank(method="average").to_numpy()
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def ctr_metrics(y, p, users=None):
    """For impression logs with clicks: AUC, GAUC, LogLoss, normalized entropy (NE)
    and calibration (predicted clicks / observed clicks, ideally close to 1)."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    logloss = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    base = y.mean()
    out = {
        "auc": auc(y, p),
        "logloss": logloss,
        "ne": logloss / float(-(base * np.log(base) + (1 - base) * np.log(1 - base))),
        "calibration": float(p.sum() / y.sum()),
    }
    if users is not None:
        g = pd.DataFrame({"u": users, "y": y, "p": p})
        per = [(auc(d["y"], d["p"]), len(d)) for _, d in g.groupby("u")]
        per = [(a, n) for a, n in per if not np.isnan(a)]
        out["gauc"] = float(sum(a * n for a, n in per) / sum(n for _, n in per))
    return out