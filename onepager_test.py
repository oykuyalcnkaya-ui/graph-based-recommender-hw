"""Test-split scoring and the experiments section of the one-pager."""
import json
import pickle
import time

import numpy as np
import pandas as pd

import onepager as O
from onepager import (DATA, GRID, NI, NU, OUT, SEEDS, SIGNALS, STAGE, TYPE, EASE, LightGCN, M, Main, MostPopular, NeuMF, RP3beta,
                      TextKernel, ctx, feats, full, inter, lists, meta, np as _np, prov, score_lists, test, tk, track, train, valid)
from rec.constraint import rerank
from rec.graph import describe

track.init("sqlite:///mlflow.db", "week12-onepager")
MET = ("recall", "ndcg", "mrr")


def params():
    return {k: v[1] for k, v in json.load(open(OUT / "best.json")).items()}


def parts(c, p, seed):
    return dict(neumf=NeuMF(**p["NeuMF"], seed=seed).fit(c), ease=EASE(**p["EASE"]).fit(c),
                walk=RP3beta(**p["RP3beta"]).fit(c), text=TextKernel().fit(c))


class Book:
    def __init__(self):
        self.rows, self.per = [], {}

    def add(self, name, prm, recs, st="test", **extra):
        """recs: one top-10 array per seed. Per-user scores are averaged over seeds, then bootstrapped."""
        with track.run(name, prm, {"split": st}) as rid:
            r = [score_lists(x, st) for x in recs]
            pu = sum(x[1].set_index("user")[list(MET)] for x in r) / len(r)
            lo, hi = tk.bootstrap_ci(pu.ndcg)
            row = dict(model=name, run=rid[:8], **{m: pu[m].mean() for m in MET}, ndcg_lo=lo, ndcg_hi=hi,
                       coverage=np.mean([x[0]["coverage@10"] for x in r]), diversity=np.mean([x[0]["ild@10"] for x in r]),
                       seed_sd=np.std([x[0]["ndcg@10"] for x in r]), users=len(pu), **extra)
            track.log({k: v for k, v in row.items() if isinstance(v, (int, float))})
        self.rows.append(row)
        self.per[name] = pu
        print(f"{name:26s} ndcg {row['ndcg']:.4f} [{lo:.4f}, {hi:.4f}] rec {row['recall']:.4f} mrr {row['mrr']:.4f} cov {row['coverage']:.3f} div {row['diversity']:.3f} {extra}", flush=True)
        return pu


def stage_test():
    from notebook_models import BPRMFModel, FixedHybridKGLTRModel
    p, c, b = params(), STAGE["test"].c, Book()
    b.add("MostPopular", {}, [lists(MostPopular().fit(c), "test")])
    for n in ("ItemKNN", "EASE", "SVD", "iALS", "P3alpha", "RP3beta"):
        t0 = time.time()
        m = GRID[n][0](**p[n]).fit(c)
        dt = time.time() - t0
        ms = [m] if n not in ("SVD", "iALS") else [GRID[n][0](**p[n], seed=s).fit(c) for s in SEEDS]
        b.add(n, p[n], [lists(x, "test") for x in ms], fit_s=dt)
    vb = tk.evaluate_lists(tk.top_k(BPRMFModel(seed=2026).fit(train).score, STAGE["val"].users, STAGE["val"].seen), STAGE["val"].users, valid, train, NI)[0]["ndcg@10"]
    b.add("BPR-MF (notebook)", {}, [lists(BPRMFModel(seed=s).fit(full), "test") for s in SEEDS], val_ndcg=vb)
    b.add("Hybrid-KG-LTR (notebook)", {}, [lists(FixedHybridKGLTRModel(reg=10., hub_penalty=.15, seed=s).calibrate_on_valid(train, valid).fit(full), "test") for s in SEEDS])
    lg = [LightGCN(**p["LightGCN"], seed=s).fit(c) for s in SEEDS]
    b.add("LightGCN", p["LightGCN"], [lists(m, "test") for m in lg], fit_s=np.mean([m.train_seconds for m in lg]))
    P = [parts(c, p, s) for s in SEEDS]
    b.add("NeuMF alone", p["NeuMF"], [lists(x["neumf"], "test") for x in P])
    ms = [Main(x, p["Main"]).fit(c) for x in P]
    u = STAGE["test"].users
    t0 = time.time()
    recs = [lists(m, "test") for m in ms]
    per_user = (time.time() - t0) * 1000 / len(u) / len(ms)
    cand, ok, _ = ms[0].signals(u)
    rel = test.groupby("user").item.agg(set)
    r200 = np.mean([len(rel[x] & set(cand[r][ok[r]])) / len(rel[x]) for r, x in enumerate(u)])
    left = np.mean([ok[r].sum() / (NI - STAGE["test"].seen[x].nnz) for r, x in enumerate(u)])
    b.add("Main model", p["Main"], recs, recall200=r200, share_of_unseen_kept=left, ms_per_user=per_user,
          train_s=np.mean([x["neumf"].train_seconds for x in P]), params=P[0]["neumf"].n_params)
    for tag, k in (("H1 without NeuMF", "neumf"), ("H2 without random walk", "walk"), ("H3 without text", "text"), ("Without EASE signal", "ease")):
        w = {**p["Main"], k: 0.0}
        b.add(tag, w, [lists(Main(x, w).fit(c), "test") for x in P])
    b.add("No candidate stage", p["Main"], [lists(Main(x, p["Main"], n_cand=NI).fit(c), "test") for x in P])
    pickle.dump((b.rows, b.per, P), open(OUT / "test.pkl", "wb"))
    pd.DataFrame(b.rows).to_csv(OUT / "results.csv", index=False)
    pd.concat({k: v.ndcg for k, v in b.per.items()}, axis=1).to_csv(OUT / "ndcg_per_user.csv")

    title = prov.set_index("user").title
    rows = []
    for x, y in [("Main model", "EASE")] + [("Main model", t) for t in ("H1 without NeuMF", "H2 without random walk", "H3 without text", "Without EASE signal", "No candidate stage")] + \
                [("LightGCN", "EASE"), ("RP3beta", "EASE"), ("iALS", "EASE"), ("Main model", "Hybrid-KG-LTR (notebook)")]:
        d = b.per[x].ndcg - b.per[y].ndcg
        g = d.groupby(title.reindex(d.index)).agg(["sum", "size"]).values
        rng = np.random.default_rng(0)
        ix = rng.integers(0, len(g), (5000, len(g)))
        cl = g[ix, 0].sum(1) / g[ix, 1].sum(1)
        rows.append(dict(a=x, b=y, **M.paired(b.per[x].ndcg, b.per[y].ndcg), title_lo=np.quantile(cl, .025), title_hi=np.quantile(cl, .975)))
    t = pd.DataFrame(rows)
    t["p_holm3"] = np.nan
    t.loc[1:3, "p_holm3"] = M.holm(t.p_perm[1:4])
    t.to_csv(OUT / "tests.csv", index=False)
    print(t.round(4).to_string())
