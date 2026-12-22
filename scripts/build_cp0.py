"""Builds interactions.csv and items.csv for CP0 from the extracted edit files."""
import argparse
import glob
import json

import numpy as np
import pandas as pd

a = argparse.ArgumentParser()
a.add_argument("--raw", required=True)
a.add_argument("--cards", required=True, help="project card dataset (csv)")
a.add_argument("--titles", required=True, help="QID -> English article title (json)")
a.add_argument("--start", default="2025-01-01")
a.add_argument("--end", default="2026-12-01")
a.add_argument("--min_items", type=int, default=2)
a.add_argument("--out", default="data")
a = a.parse_args()

cols = ["timestamp", "gid", "lid", "item_id", "minor", "value", "reverted", "is_revert", "rev"]
raw = []
for f in sorted(glob.glob(f"{a.raw}/*.tsv")):
    x = pd.read_csv(f, sep="\t", header=None, names=cols, quoting=3, dtype=str)
    x["wiki"] = f.split("/")[-1][:2]
    raw.append(x)
d = pd.concat(raw, ignore_index=True)
d["timestamp"] = pd.to_datetime(d.timestamp, utc=True)
d = d[(d.timestamp >= a.start) & (d.timestamp < a.end) & d.gid.notna()]
stats = {"edits by registered non-bot accounts": len(d), "accounts": d.gid.nunique()}
# drop vandalism and similar: edits that were undone
d = d[d.reverted != "true"]
stats["after dropping undone edits"] = len(d)
n = d.groupby("gid").item_id.nunique()
d = d[d.gid.isin(n.index[n >= a.min_items])]
stats[f"after keeping accounts with {a.min_items}+ articles"] = len(d)

rng = np.random.default_rng(343)
g = rng.permutation(np.array(sorted(d.gid.unique())))
d["user_id"] = d.gid.map({x: f"u{k:05d}" for k, x in enumerate(g, 1)})
d["event_type"] = np.select([d.is_revert == "true", d.minor == "true"], ["revert", "minor_edit"], "edit")
d["value"] = d.value.fillna(0).astype(int)
d = d.sort_values(["timestamp", "user_id"], kind="stable")
stats["by wiki"] = d.wiki.value_counts().to_dict()

c = pd.read_csv(a.cards, usecols=["artwork_qid", "artwork_label", "context_qid", "context_label", "relation_type"])
en = json.load(open(a.titles))
art = c.drop_duplicates("artwork_qid").set_index("artwork_qid").artwork_label
ctx = c.groupby("context_qid").agg(label=("context_label", "first"),
                                   t=("relation_type", lambda s: "Artist" if (s == "Artist").any() else s.mode()[0]))
rows = [(q, "Artwork", en.get(q) or l) for q, l in art.items()]
rows += [(q, r.t, en.get(q) or r.label) for q, r in ctx.iterrows() if q not in art.index]
items = pd.DataFrame(rows, columns=["item_id", "category", "title"]).sort_values("item_id")
items["title"] = items.title.str.replace("_", " ")
items = items[items.item_id.isin(d.item_id)]
d["timestamp"] = d.timestamp.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
d[["user_id", "item_id", "timestamp", "event_type", "value"]].to_csv(f"{a.out}/interactions.csv", index=False)
items.to_csv(f"{a.out}/items.csv", index=False)
p = d.groupby("user_id").item_id.nunique()
stats.update({"final interactions": len(d), "final users": d.user_id.nunique(), "final items": d.item_id.nunique(),
              "distinct user-item pairs": int(p.sum()), "users with 5+ items": int((p >= 5).sum()),
              "first": d.timestamp.min(), "last": d.timestamp.max()})
json.dump(stats, open(f"{a.out}/build_stats.json", "w"), indent=1)
print(json.dumps(stats, indent=1))
