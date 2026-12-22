"""Why a user got these ten items: python explain.py --user <id> [--config configs/full.json]"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd

from rec.data import load, time_split
from rec.models import Ctx, ItemItem

ap = argparse.ArgumentParser()
ap.add_argument("--user", required=True)
ap.add_argument("--config", default="configs/full.json")
ap.add_argument("--out", default=None)
a = ap.parse_args()
cfg = json.load(open(a.config))
out = a.out or cfg["out"]
inter, items = load(f"{cfg['data']}/interactions.csv", f"{cfg['data']}/items.csv")
s = time_split(inter, items, cfg["val_days"], cfg["test_days"])
if a.user not in set(s.users):
    raise SystemExit(f"Unknown user {a.user}. Example ids: {', '.join(s.users[:5])}")
u = np.array([np.searchsorted(s.users, a.user)])
ctx = Ctx(s, "final")
m = pickle.load(open(f"{out}/final_model.pkl", "rb"))["model"]
meta = items.drop_duplicates("item_id").set_index("item_id")
name = lambda i: f"{s.items[i]} {str(meta.title.get(s.items[i], ''))[:34]}" if "title" in meta else s.items[i]

h = ctx.df[ctx.df.u == u[0]].sort_values("ts")
print(f"User {a.user}: {len(h)} events on {h.i.nunique()} items. Latest:")
for r in h.drop_duplicates("i", keep="last").tail(8).itertuples():
    print(f"  {pd.to_datetime(r.ts, unit='s'):%Y-%m-%d %H:%M}  {name(r.i)}")

seen = ctx.X[u]
cand, z = m.parts(u, seen)
sc = m.combine(z)[0]
top = np.argsort(-sc, kind="stable")[:10]
w = {"ranker": 1.0, "retrieval": m.p["w_ret"], "popularity": m.p["w_pop"]}
walk = next(r for r in m.retrievers if isinstance(r, ItemItem))
hist = seen.indices
print("\nTop 10 (score = " + " + ".join(f"{w[k]:g} x {k}" for k in z) + ", each standardized within the 200 candidates)")
for n, j in enumerate(top, 1):
    i = cand[0][j]
    parts = "  ".join(f"{k} {w[k] * z[k][0][j]:+.2f}" for k in z)
    S = walk.S[hist, i]
    S = np.asarray(S.todense()).ravel() if hasattr(S, "todense") else np.asarray(S).ravel()
    why = [name(hist[q]) for q in np.argsort(-S)[:2] if S[q] > 0]
    print(f"{n:2d}. {name(i):48s} {sc[j]:+.2f}  ({parts})\n      " + (f"linked by {walk.name} to: " + "; ".join(why) if why else "no link to this user's items: ranked by sequence model and popularity"))
