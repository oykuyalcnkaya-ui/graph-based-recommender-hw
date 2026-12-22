"""Plants known modifications in our own copy, to test the detectors. Never applied to the issued file."""
import numpy as np
import pandas as pd

from .data import DAY


def plant(d, items, seed=0):
    rng = np.random.default_rng(seed)
    d, items = d.copy(), items.copy()
    key = []
    lo, hi = d.ts.min(), d.ts.max()
    pop = d.groupby("item_id").user_id.nunique().sort_values(ascending=False)
    ids = pop.index.values
    users = d.user_id.unique()
    add = []

    def note(kind, entity, xs):
        key.extend((kind, entity, x) for x in xs)

    # 1 duplicated rows for 10 active users
    act = d.user_id.value_counts()
    us = rng.choice(act.index[act >= 5], 10, replace=False)
    for u in us:
        add.append(d[d.user_id == u].sample(frac=0.6, random_state=seed))
    note("duplicate_rows", "user", us)
    # 2 bots on an even clock, popular items
    for b in range(5):
        u, t0, step = f"bot{b}", rng.integers(lo, hi - 30 * DAY), rng.integers(40, 900)
        it = rng.choice(ids[:400], 40, replace=False)
        add.append(pd.DataFrame({"user_id": u, "item_id": it, "ts": t0 + step * np.arange(40) + rng.integers(-2, 3, 40)}))
        note("regular_clock", "user", [u])
    # 3 a pushing ring: 25 users, one cold target each group, shared filler
    tgt = rng.choice(ids[-600:], 2, replace=False)
    for g, target in enumerate(tgt):
        filler = rng.choice(ids[:150], 6, replace=False)
        t0 = rng.integers(lo + 30 * DAY, hi - 10 * DAY)
        for q in range(25):
            u = f"ring{g}_{q}"
            it = np.r_[[target], rng.choice(filler, 5, replace=False)]
            add.append(pd.DataFrame({"user_id": u, "item_id": it, "ts": t0 + rng.integers(0, DAY, len(it))}))
            note("coordinated_users", "user", [u])
    note("item_spike", "item", tgt)
    # 4 cloned users, shifted by a few days
    for c, u in enumerate(rng.choice(act.index[(act >= 8) & (act <= 60)], 8, replace=False)):
        x = d[d.user_id == u][["item_id", "ts"]].assign(user_id=f"clone{c}")
        x["ts"] = (x.ts + 3 * DAY).clip(upper=hi)
        if x.item_id.nunique() >= 4:
            add.append(x)
            note("coordinated_users", "user", [u, f"clone{c}"])
    # 5 four days removed
    days = rng.choice(np.arange(lo // DAY + 10, hi // DAY - 10), 4, replace=False)
    d = d[~((d.ts // DAY).isin(days) & (rng.random(len(d)) < 0.9))]
    note("volume_gap", "day", [str(pd.to_datetime(x * DAY, unit="s").date()) for x in days])
    # 6 category labels swapped on 20 popular items
    sw = rng.choice(ids[:300], 20, replace=False)
    cats = items.category.unique()
    m = items.item_id.isin(sw)
    items.loc[m, "category"] = [rng.choice(cats[cats != c]) for c in items.loc[m, "category"]]
    note("category_mismatch", "item", sw)
    # 7 one item split into two ids, five times
    for s, i in enumerate(rng.choice(ids[:200], 5, replace=False)):
        k = d.index[(d.item_id == i)]
        k = k[rng.random(len(k)) < 0.5]
        d.loc[k, "item_id"] = f"split{s}"
        items = pd.concat([items, items[items.item_id == i].assign(item_id=f"split{s}")], ignore_index=True)
        note("item_twin", "item", [i, f"split{s}"])
    d = pd.concat([d, *add], ignore_index=True).sort_values("ts", kind="stable").reset_index(drop=True)
    return d, items, pd.DataFrame(key, columns=["kind", "entity", "id"])
