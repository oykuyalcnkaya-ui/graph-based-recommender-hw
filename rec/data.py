"""Loading, CP0 checks, global time split and leakage checks."""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp

DAY = 86400


def load(inter_path, items_path):
    inter = pd.read_csv(inter_path, dtype={"user_id": str, "item_id": str})
    items = pd.read_csv(items_path, dtype={"item_id": str})
    ts = inter["timestamp"]
    if not pd.api.types.is_numeric_dtype(ts):
        ts = pd.to_datetime(ts, utc=True, format="ISO8601").map(lambda t: int(t.timestamp()))
    inter["ts"] = ts.astype("int64")
    return inter, items


def cp0_check(inter, items):
    weeks = (inter.ts.max() - inter.ts.min()) / (7 * DAY)
    rows = [("interactions", len(inter), 20000), ("users", inter.user_id.nunique(), 1000),
            ("items with interactions", inter.item_id.nunique(), 500), ("weeks covered", round(weeks, 1), 8)]
    out = pd.DataFrame(rows, columns=["check", "value", "minimum"])
    out["ok"] = out.value >= out.minimum
    return out


@dataclass
class Split:
    """train/val/test hold integer (u, i, ts), sorted by time.

    The task is next *new* item: targets are items the user never touched
    before the window opens. Repeats are dropped from the targets, and seen
    items are masked at ranking time.
    """
    users: np.ndarray
    items: np.ndarray
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    t_val: int
    t_test: int
    n_users: int = field(init=False)
    n_items: int = field(init=False)

    def __post_init__(self):
        self.n_users, self.n_items = len(self.users), len(self.items)

    def history(self, stage):
        """What a model may see: train for 'val', train+val for 'test', all rows for 'final'."""
        if stage == "val":
            return self.train
        if stage == "final":
            return pd.concat([self.train, self.val, self.test], ignore_index=True)
        return pd.concat([self.train, self.val], ignore_index=True)

    def cutoff(self, stage):
        return {"val": self.t_val, "test": self.t_test, "final": int(self.test.ts.max()) + 1}[stage]

    def targets(self, stage):
        """dict user -> array of new items in the window (warm users only)."""
        hist, win = self.history(stage), self.val if stage == "val" else self.test
        seen = set(zip(hist.u.values, hist.i.values))
        warm = set(hist.u.unique())
        out = {}
        for u, i in win[["u", "i"]].drop_duplicates().itertuples(index=False):
            if u in warm and (u, i) not in seen:
                out.setdefault(u, []).append(i)
        return {u: np.array(v) for u, v in out.items()}


def encode(inter, items):
    """Integer ids. The catalogue is every row of items.csv plus any extra interacted id."""
    catalogue = np.array(sorted(set(items.item_id) | set(inter.item_id)))
    users = np.array(sorted(inter.user_id.unique()))
    df = pd.DataFrame({"u": np.searchsorted(users, inter.user_id.values.astype(str)),
                       "i": np.searchsorted(catalogue, inter.item_id.values.astype(str)),
                       "ts": inter.ts.values})
    return users, catalogue, df.sort_values(["ts", "u", "i"], kind="stable").reset_index(drop=True)


def time_split(inter, items, val_days=28, test_days=28):
    users, catalogue, df = encode(inter, items)
    end = df.ts.max() + 1
    t_test, t_val = end - test_days * DAY, end - (test_days + val_days) * DAY
    return Split(users, catalogue, df[df.ts < t_val].reset_index(drop=True),
                 df[(df.ts >= t_val) & (df.ts < t_test)].reset_index(drop=True),
                 df[df.ts >= t_test].reset_index(drop=True), int(t_val), int(t_test))


def leakage_report(s, n_raw):
    """Each line must be True. Checked on the split itself, not assumed."""
    test_t = s.targets("test")
    hist = s.history("test")
    seen = set(zip(hist.u, hist.i))
    checks = {
        "train ends before validation starts": s.train.ts.max() < s.val.ts.min(),
        "validation ends before test starts": s.val.ts.max() < s.test.ts.min(),
        "no test target was seen in the history": not any((u, i) in seen for u, v in test_t.items() for i in v),
        "every evaluated user has history": set(test_t) <= set(hist.u),
        "rows are conserved": len(s.train) + len(s.val) + len(s.test) == n_raw,
    }
    return pd.DataFrame({"check": list(checks), "ok": list(checks.values())})


def matrix(df, s, weight=None):
    """User x item CSR, binary by default; `weight` maps the frame to row weights."""
    w = np.ones(len(df), dtype=np.float32) if weight is None else weight(df).astype(np.float32)
    m = sp.csr_matrix((w, (df.u, df.i)), shape=(s.n_users, s.n_items), dtype=np.float32)
    if weight is None:
        m.data[:] = 1.0
    return m


def sequences(df, n_users):
    """Per-user item sequence in time order; consecutive repeats collapsed."""
    seqs = [[] for _ in range(n_users)]
    for u, i in df.sort_values("ts", kind="stable")[["u", "i"]].itertuples(index=False):
        if not seqs[u] or seqs[u][-1] != i:
            seqs[u].append(i)
    return seqs
