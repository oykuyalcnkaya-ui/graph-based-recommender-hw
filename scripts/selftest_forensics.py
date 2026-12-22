"""Precision and recall of each detector on modifications we planted ourselves."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import argparse

import pandas as pd

from rec import forensics, inject
from rec.data import load

a = argparse.ArgumentParser()
a.add_argument("--data", default="data")
a.add_argument("--seeds", type=int, default=3)
a.add_argument("--out", default=None)
a = a.parse_args()
d, items = load(f"{a.data}/interactions.csv", f"{a.data}/items.csv")
clean = forensics.run(d, items)
print("Flags on the untouched data:\n", clean.kind.value_counts().to_string() or "none")
rows = []
for s in range(a.seeds):
    x, it, key = inject.plant(d, items, s)
    r = forensics.run(x, it)
    for k in key.kind.unique():
        got, true = set(r[r.kind == k].id), set(key[key.kind == k].id)
        rows.append((k, s, len(true), len(got), len(got & true) / max(len(got), 1), len(got & true) / len(true)))
    allg, allt = set(r.id), set(key.id)
    rows.append(("ANY", s, len(allt), len(allg), len(allg & allt) / max(len(allg), 1), len(allg & allt) / len(allt)))
t = pd.DataFrame(rows, columns=["kind", "seed", "planted", "flagged", "precision", "recall"])
t = t.groupby("kind").mean().drop(columns="seed").round(3)
print(t.to_string())
if a.out:
    t.to_csv(a.out)
