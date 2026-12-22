"""Small sample for the smoke run: most of the active users, whole catalogue."""
import argparse
import os

import pandas as pd

a = argparse.ArgumentParser()
a.add_argument("--data", default="data")
a.add_argument("--out", default="data_smoke")
a.add_argument("--users", type=int, default=1200)
a = a.parse_args()
d = pd.read_csv(f"{a.data}/interactions.csv", dtype={"user_id": str, "item_id": str})
n = d.groupby("user_id").item_id.nunique()
pool = n.index[n >= 2]
keep = pd.Series(pool).sample(min(a.users, len(pool)), random_state=0)
os.makedirs(a.out, exist_ok=True)
d[d.user_id.isin(keep)].to_csv(f"{a.out}/interactions.csv", index=False)
pd.read_csv(f"{a.data}/items.csv", dtype=str).to_csv(f"{a.out}/items.csv", index=False)
