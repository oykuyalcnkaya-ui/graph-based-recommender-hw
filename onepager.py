"""Week 12 one-pager: every number on the form, from the unchanged project interactions.

Data and metrics are the ones the exam notebook used: prepared_interactions.csv (rebuilt by
scripts/rebuild_interactions.py) and recsys_project_toolkit.py (random split, seed 2026).
Stages: python onepager.py check | tune | test | extras
"""
import json
import pickle
import sys
import time
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent / "scripts"))
import recsys_project_toolkit as tk  # noqa: E402
from rec import metrics as M, track  # noqa: E402
from rec.constraint import rerank  # noqa: E402
from rec.data import matrix  # noqa: E402
from rec.graph import describe  # noqa: E402
from rec.models import EASE, IALS, ItemKNN, Model, MostPopular, P3alpha, RP3beta  # noqa: E402
from rec.neural import LightGCN  # noqa: E402

DATA, OUT = Path("data"), Path("runs/onepager")
OUT.mkdir(parents=True, exist_ok=True)
SEEDS, SPLIT_SEED, N_CAND = [2026, 2027, 2028], 2026, 200
torch.set_num_threads(4)

inter = pd.read_csv(DATA / "prepared_interactions.csv")
feats = np.load(DATA / "item_features.npy")
meta = pd.read_csv(DATA / "item_metadata.csv").sort_values("item")
prov = pd.read_csv(DATA / "user_provenance.csv").sort_values("user")
NU, NI = inter.user.max() + 1, inter.item.max() + 1
train, valid, test, drop = tk.random_split(inter, 0.1, 0.1, seed=SPLIT_SEED)
full = pd.concat([train, valid], ignore_index=True)
TYPE = pd.factorize(meta.relation_type)[0]


def ctx(df):
    s = NS(n_users=NU, n_items=NI)
    d = df.rename(columns={"user": "u", "item": "i"})
    return NS(s=s, df=d, X=matrix(d, s))


STAGE = {"val": NS(c=ctx(train), seen=tk.seen_matrix(train, NU, NI), target=valid, fit=train),
         "test": NS(c=ctx(full), seen=tk.seen_matrix(full, NU, NI), target=test, fit=full)}
for _s in STAGE.values():
    _s.users = _s.target.user.unique()


def score_lists(recs, st):
    return tk.evaluate_lists(recs, STAGE[st].users, STAGE[st].target, STAGE[st].fit, NI, k=10, item_features=feats)


def lists(model, st):
    return tk.top_k(model.score, STAGE[st].users, STAGE[st].seen, k=10)


# ---------------------------------------------------------------- models that only this study needs
class SVD(Model):
    def fit(self, c):
        from sklearn.decomposition import TruncatedSVD
        s = TruncatedSVD(n_components=self.p["dim"], random_state=self.p.get("seed", 2026))
        self.P = s.fit_transform(c.X.astype(np.float64)) @ s.components_
        return self

    def score(self, users):
        return self.P[users]


class TextKernel(Model):
    """MiniLM card-to-card similarity summed over the user's cards."""

    def fit(self, c):
        S = feats @ feats.T
        np.fill_diagonal(S, 0)
        self.P = c.X @ S
        return self

    def score(self, users):
        return self.P[users]


class NeuMF(Model):
    """GMF and MLP branches with a joint output layer (He et al., 2017), BCE with sampled negatives."""

    def fit(self, c, on_epoch=None):
        p = self.p
        torch.manual_seed(p["seed"])
        d = p["dim"]
        self.net = nn.ModuleDict(dict(ug=nn.Embedding(NU, d), ig=nn.Embedding(NI, d), um=nn.Embedding(NU, d), im=nn.Embedding(NI, d),
                                      mlp=nn.Sequential(nn.Linear(2 * d, 2 * d), nn.ReLU(), nn.Dropout(p["dropout"]), nn.Linear(2 * d, d), nn.ReLU()),
                                      out=nn.Linear(2 * d, 1)))
        for k in ("ug", "ig", "um", "im"):
            nn.init.normal_(self.net[k].weight, std=0.05)
        opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], weight_decay=p["wd"])
        X = c.X.tocoo()
        U, I = torch.as_tensor(X.row, dtype=torch.long), torch.as_tensor(X.col, dtype=torch.long)
        t0 = time.time()
        for ep in range(p["epochs"]):
            self.net.train()
            u, i = U.repeat(1 + p["neg"]), torch.cat([I, torch.randint(0, NI, (len(I) * p["neg"],))])
            y = torch.zeros(len(u))
            y[:len(U)] = 1
            perm = torch.randperm(len(u))
            for b in range(0, len(u), p["batch"]):
                j = perm[b:b + p["batch"]]
                loss = F.binary_cross_entropy_with_logits(self._f(u[j], i[j]), y[j])
                opt.zero_grad()
                loss.backward()
                opt.step()
            if on_epoch and on_epoch(ep + 1, self):
                break
        self.train_seconds = time.time() - t0
        self.n_params = sum(q.numel() for q in self.net.parameters())
        return self

    def _f(self, u, i):
        n = self.net
        return n["out"](torch.cat([n["ug"](u) * n["ig"](i), n["mlp"](torch.cat([n["um"](u), n["im"](i)], -1))], -1)).squeeze(-1)

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        u = torch.as_tensor(np.asarray(users))
        return self._f(u.repeat_interleave(NI), torch.arange(NI).repeat(len(u))).view(len(u), NI).numpy()


SIGNALS = ("neumf", "ease", "walk", "text")


class Main(Model):
    """Stage 1: EASE keeps 200 candidates. Stage 2: weighted sum of four z-scored signals, NeuMF among them."""

    def __init__(self, parts, w, n_cand=N_CAND):
        super().__init__(w=w)
        self.parts, self.n_cand = parts, n_cand

    def fit(self, c):
        self.seen = c.X.toarray() > 0
        return self

    def signals(self, users):
        e = np.where(self.seen[users], -np.inf, self.parts["ease"].score(users))
        cand = np.argsort(-e, axis=1, kind="stable")[:, :self.n_cand]
        ok = np.isfinite(np.take_along_axis(e, cand, 1))
        z = {}
        for k in SIGNALS:
            v = np.where(ok, np.take_along_axis(np.asarray(self.parts[k].score(users), dtype=np.float64), cand, 1), np.nan)
            z[k] = np.nan_to_num((v - np.nanmean(v, 1, keepdims=True)) / (np.nanstd(v, 1, keepdims=True) + 1e-9))
        return cand, ok, z

    def score(self, users):
        cand, ok, z = self.signals(users)
        s = sum(self.p["w"][k] * z[k] for k in SIGNALS)
        out = np.full((len(users), NI), -1e9)
        np.put_along_axis(out, cand, np.where(ok, s, -1e9), 1)
        return out


GRID = {
    "ItemKNN": (ItemKNN, dict(k=[10, 20, 50, 100, 221], shrink=[0, 5, 20, 50, 100])),
    "EASE": (EASE, dict(l2=[0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300])),
    "SVD": (SVD, dict(dim=[8, 16, 32, 48, 64, 96, 128])),
    "iALS": (IALS, dict(dim=[32, 64, 128], reg=[0.1, 1, 10], alpha=[1, 5, 20])),
    "P3alpha": (P3alpha, dict(k=[10, 20, 50, 221], alpha=[0.4, 0.7, 1.0, 1.5, 2.0])),
    "RP3beta": (RP3beta, dict(k=[10, 20, 50, 221], alpha=[0.4, 0.7, 1.0, 1.5, 2.0], beta=[0.1, 0.3, 0.5, 0.7])),
}


def grid(g):
    import itertools
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def val_ndcg(model):
    return score_lists(lists(model, "val"), "val")[0]["ndcg@10"]


def tune_epochs(cls, base, every, patience, max_ep):
    best = [-1, 0]

    def cb(ep, m):
        if ep % every == 0:
            v = val_ndcg(m)
            if v > best[0]:
                best[:] = [v, ep]
        return ep - best[1] >= patience

    cls(**{**base, "epochs": max_ep, "seed": SEEDS[0]}).fit(STAGE["val"].c, cb)
    return best


def stage_check():
    """Do the notebook's stored scores come out again? Uses the notebook's own settings."""
    old = {"MostPopular": (.306330, .404059, .336878), "EASE (reg 10)": (.689561, .837195, .701975), "SVD (k 32)": (.399003, .560543, .410880)}
    rows = []
    for n, f in {"MostPopular": lambda s: MostPopular(), "EASE (reg 10)": lambda s: EASE(l2=10), "SVD (k 32)": lambda s: SVD(dim=32, seed=s)}.items():
        r = [score_lists(lists(f(s).fit(STAGE["test"].c), "test"), "test")[0] for s in (SEEDS if "SVD" in n else SEEDS[:1])]
        rows.append((n, old[n][0], np.mean([x["ndcg@10"] for x in r]), old[n][1], np.mean([x["recall@10"] for x in r]), old[n][2], np.mean([x["mrr@10"] for x in r]), r[0]["users_evaluated"]))
    t = pd.DataFrame(rows, columns=["model", "ndcg_old", "ndcg_now", "recall_old", "recall_now", "mrr_old", "mrr_now", "users"])
    t.to_csv(OUT / "check_old_scores.csv", index=False)
    print(t.round(4).to_string(index=False))
    print({k: len(v) for k, v in dict(train=train, valid=valid, test=test).items()}, "eval users", len(STAGE["test"].users), len(STAGE["val"].users))


def stage_tune():
    best, log = {}, []
    for n, (cls, g) in GRID.items():
        t0 = time.time()
        for p in grid(g):
            v = val_ndcg(cls(**p).fit(STAGE["val"].c))
            log.append(dict(model=n, params=json.dumps(p), val_ndcg=v))
            if v > best.get(n, (-1,))[0]:
                best[n] = (v, p)
        print(n, best[n], round(time.time() - t0, 1), "s", flush=True)
    for n, cls, combos, (ev, pat, mx) in (
            ("LightGCN", LightGCN, [dict(dim=64, layers=L, lr=0.01, l2=r, batch=2048) for L in (1, 2, 3) for r in (1e-4, 1e-3)], (5, 20, 100)),
            ("NeuMF", NeuMF, [dict(dim=d, lr=0.003, wd=w, neg=4, batch=2048, dropout=0.2) for d in (32, 64) for w in (1e-6, 1e-5)], (2, 8, 60))):
        for p in combos:
            v, ep = tune_epochs(cls, p, ev, pat, mx)
            log.append(dict(model=n, params=json.dumps({**p, "epochs": ep}), val_ndcg=v))
            if v > best.get(n, (-1,))[0]:
                best[n] = (v, {**p, "epochs": ep})
        print(n, best[n], flush=True)
    # stage 2 weights: random search on validation only
    c = STAGE["val"].c
    parts = dict(neumf=NeuMF(**best["NeuMF"][1], seed=SEEDS[0]).fit(c), ease=EASE(**best["EASE"][1]).fit(c),
                 walk=RP3beta(**best["RP3beta"][1]).fit(c), text=TextKernel().fit(c))
    m = Main(parts, dict.fromkeys(SIGNALS, 1.0)).fit(c)
    u = STAGE["val"].users
    cand, ok, z = m.signals(u)
    rng = np.random.default_rng(0)
    W = np.vstack([np.eye(4), np.full((1, 4), .25), rng.dirichlet(np.full(4, .7), 400)])
    top = (-1, None)
    for w in W:
        s = np.where(ok, sum(a * z[k] for a, k in zip(w, SIGNALS)), -np.inf)
        o = np.argsort(-s, 1, kind="stable")[:, :10]
        v = score_lists(np.take_along_axis(cand, o, 1), "val")[0]["ndcg@10"]
        if v > top[0]:
            top = (v, {k: round(float(a), 4) for a, k in zip(w, SIGNALS)})
    best["Main"] = top
    print("Main", top)
    pd.DataFrame(log).to_csv(OUT / "tuning.csv", index=False)
    json.dump(best, open(OUT / "best.json", "w"), indent=1)


if __name__ == "__main__":
    for st in sys.argv[1:]:
        if st in ("check", "tune"):
            {"check": stage_check, "tune": stage_tune}[st]()
        else:
            import onepager_test
            getattr(onepager_test, "stage_" + st)()
