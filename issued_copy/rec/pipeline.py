"""Tasks 1, 2 and 6: tune on validation, refit on train+validation, test once."""
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics as M, track
from .models import CLASSIC, Ctx
from .neural import LightGCN, SASRec
from .twostage import TwoStage

NEURAL = {"SASRec": SASRec, "LightGCN": LightGCN}


class Bench:
    def __init__(self, split, items, cfg, out):
        self.s, self.cfg, self.out = split, cfg, Path(out)
        self.out.mkdir(parents=True, exist_ok=True)
        cat = items.drop_duplicates("item_id").set_index("item_id")["category"] if "category" in items else pd.Series(dtype=str)
        self.cat_names = cat.reindex(split.items).fillna("unknown").values.astype(str)
        self.cat = pd.factorize(self.cat_names)[0]
        self.ctx = {st: Ctx(split, st) for st in ("val", "test")}
        self.tgt = {st: split.targets(st) for st in ("val", "test")}
        self.eval_users = {st: np.array(sorted(self.tgt[st])) for st in self.tgt}

    # ---- evaluation
    def rec(self, model, stage, users=None):
        users = self.eval_users[stage] if users is None else users
        seen = self.ctx[stage].X[users]
        if isinstance(model, TwoStage):
            return model.rank(users, seen)
        return M.topk(model.score(users), seen)

    def evaluate(self, model, stage, rec=None):
        rec = self.rec(model, stage) if rec is None else rec
        pu = M.per_user(rec, self.eval_users[stage], self.tgt[stage])
        return pu, dict(pu.mean(), coverage=M.coverage(rec, self.s.n_items), diversity=M.diversity(rec, self.cat))

    # ---- tuning
    def tune_classic(self, name):
        grid, best, log = self.cfg["grids"][name], None, []
        keys = list(grid)
        for combo in itertools.product(*grid.values()):
            p = dict(zip(keys, combo))
            _, m = self.evaluate(CLASSIC[name](**p).fit(self.ctx["val"]), "val")
            log.append({**p, **m})
            if best is None or m["ndcg"] > best[1]["ndcg"]:
                best = (p, m)
        return best, pd.DataFrame(log)

    def tune_neural(self, name):
        """Early stopping picks the epoch count; it is then fixed for the refit."""
        spec, best, log = self.cfg["neural"][name], None, []
        keys = list(spec["grid"])
        for combo in itertools.product(*spec["grid"].values()):
            p = {**spec["base"], **dict(zip(keys, combo)), "seed": 0}
            top = {"ndcg": -1, "ep": 0}

            def on_epoch(ep, model):
                if ep % spec["eval_every"]:
                    return False
                _, m = self.evaluate(model, "val")
                if m["ndcg"] > top["ndcg"]:
                    top.update(m, ep=ep)
                return ep - top["ep"] >= spec["patience"]

            NEURAL[name](**p).fit(self.ctx["val"], on_epoch)
            log.append({**p, **top})
            if best is None or top["ndcg"] > best[1]["ndcg"]:
                best = ({**p, "epochs": top["ep"]}, dict(top))
        return best, pd.DataFrame(log)


def _tune_twostage(b, retr, ranker, pop, cfg):
    """Pick fusion weights on validation from cached signals."""
    users = b.eval_users["val"]
    base = TwoStage(retr, ranker, pop, n_cand=cfg["n_cand"])
    c, z = base.parts(users, b.ctx["val"].X[users])
    best = None
    for wr, wp in itertools.product(cfg["w_ret"], cfg["w_pop"]):
        base.p.update(w_ret=wr, w_pop=wp)
        o = np.argsort(-base.combine(z), axis=1, kind="stable")[:, :10]
        _, m = b.evaluate(None, "val", rec=np.take_along_axis(c, o, 1))
        if best is None or m["ndcg"] > best[2]["ndcg"]:
            best = (wr, wp, m)
    hit = [np.isin(b.tgt["val"][u], c[r]).mean() for r, u in enumerate(users)]
    return {"w_ret": best[0], "w_pop": best[1]}, best[2], float(np.mean(hit))


def run_all(b):
    cfg, out = b.cfg, b.out
    seeds = cfg["seeds"]
    best, rows, per, fitted = {}, [], {}, {}

    def report(name, params, preds, extra=None):
        """preds: list of (seed, rec array). Per-user metrics are averaged over seeds."""
        with track.run(name, params, {"stage": "test"}) as rid:
            pus = []
            for seed, rec in preds:
                pu, m = b.evaluate(None, "test", rec=rec)
                pus.append(pu)
                track.log({f"{k}_seed{seed}": v for k, v in m.items()})
            pu = sum(pus) / len(pus)
            row = {"model": name, "run_id": rid}
            for k in ("recall", "ndcg", "mrr"):
                row[k], row[k + "_lo"], row[k + "_hi"] = M.boot_ci(pu[k])
            row["ndcg_seed_sd"] = float(np.std([p.ndcg.mean() for p in pus]))
            row["coverage"] = np.mean([M.coverage(r, b.s.n_items) for _, r in preds])
            row["diversity"] = np.mean([M.diversity(r, b.cat) for _, r in preds])
            row.update(extra or {})
            track.log({k: v for k, v in row.items() if isinstance(v, (int, float))})
        rows.append(row)
        per[name] = pu
        print(f"{name:28s} ndcg {row['ndcg']:.4f} [{row['ndcg_lo']:.4f}, {row['ndcg_hi']:.4f}] recall {row['recall']:.4f}", flush=True)

    # Task 1 and the random walks of Task 3
    for name in cfg["grids"]:
        t0 = time.time()
        (p, vm), log = b.tune_classic(name)
        log.to_csv(out / f"tune_{name}.csv", index=False)
        best[name] = p
        tune_s = time.time() - t0
        t0 = time.time()
        fitted[name] = CLASSIC[name](**p).fit(b.ctx["test"])
        report(name, p, [(0, b.rec(fitted[name], "test"))], {"val_ndcg": vm["ndcg"], "tune_s": tune_s, "fit_s": time.time() - t0})

    # Neural models, tuned once and refitted per seed
    for name in cfg["neural"]:
        (p, vm), log = b.tune_neural(name)
        log.to_csv(out / f"tune_{name}.csv", index=False)
        best[name] = p
        ms = [NEURAL[name](**{**p, "seed": s}).fit(b.ctx["test"]) for s in seeds]
        fitted[name] = ms
        report(name, p, [(s, b.rec(m, "test")) for s, m in zip(seeds, ms)],
               {"val_ndcg": vm["ndcg"], "fit_s": np.mean([m.train_seconds for m in ms]), "params": ms[0].n_params})

    # Task 2: two-stage
    ts = cfg["twostage"]
    val_m = {n: CLASSIC[n](**best[n]).fit(b.ctx["val"]) for n in set(ts["retrievers"]) | {"RecentPopular"}}
    val_rank = SASRec(**best["SASRec"]).fit(b.ctx["val"])
    w, vm, r200 = _tune_twostage(b, [val_m[n] for n in ts["retrievers"]], val_rank, val_m["RecentPopular"], ts)
    best["TwoStage"] = {**w, "n_cand": ts["n_cand"], "retrievers": ts["retrievers"]}
    retr = [fitted[n] for n in ts["retrievers"]]
    two = [TwoStage(retr, m, fitted["RecentPopular"], n_cand=ts["n_cand"], **w) for m in fitted["SASRec"]]
    fitted["TwoStage"] = two
    u = b.eval_users["test"]
    t0 = time.time()
    preds = [(s, b.rec(m, "test")) for s, m in zip(seeds, two)]
    ms_user = (time.time() - t0) * 1000 / len(u) / len(two)
    cand, _ = two[0].candidates(u, b.ctx["test"].X[u])
    r200t = float(np.mean([np.isin(b.tgt["test"][x], cand[r]).mean() for r, x in enumerate(u)]))
    report("TwoStage", best["TwoStage"], preds, {"val_ndcg": vm["ndcg"], "recall_at_200": r200t, "val_recall_at_200": r200, "ms_per_user": ms_user})

    # Ablations, one per registered hypothesis
    for tag, change in cfg["ablations"].items():
        if change.get("ranker") == "none":
            m = [TwoStage(retr, None, fitted["RecentPopular"], n_cand=ts["n_cand"], **w)]
        elif change.get("candidates") == "none":
            m = [TwoStage(retr, r, fitted["RecentPopular"], n_cand=b.s.n_items, **w) for r in fitted["SASRec"]]
        else:
            rk = [SASRec(**{**best["SASRec"], **change["sasrec"], "seed": s}).fit(b.ctx["test"]) for s in seeds]
            m = [TwoStage(retr, r, fitted["RecentPopular"], n_cand=ts["n_cand"], **w) for r in rk]
        report(tag, {**best["TwoStage"], **change}, [(s, b.rec(x, "test")) for s, x in zip(seeds, m)])

    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pd.concat({k: v.ndcg for k, v in per.items()}, axis=1).to_csv(out / "ndcg_per_user.csv")

    base = max((n for n in ("MostPopular", "RecentPopular", "ItemKNN", "EASE", "iALS") if n in per),
               key=lambda n: res.set_index("model").val_ndcg[n])
    tests = [dict(a=x, b=base, **M.paired(per[x].ndcg, per[base].ndcg)) for x in per if x != base and x not in cfg["ablations"]]
    tests += [dict(a="TwoStage", b=x, **M.paired(per["TwoStage"].ndcg, per[x].ndcg)) for x in cfg["ablations"]]
    tests = pd.DataFrame(tests)
    tests["p_holm"] = M.holm(tests.p_perm)
    tests.to_csv(out / "tests.csv", index=False)
    json.dump({"best_baseline": base, "params": best}, open(out / "best.json", "w"), indent=2, default=str)
    pickle.dump(fitted, open(out / "models.pkl", "wb"))
    return fitted, res, tests


def fit_final(b, best, seed=0):
    """Refit the chosen two-stage model on every row, for the hidden test."""
    b.ctx["final"] = Ctx(b.s, "final")
    p, t = best["params"], best["params"]["TwoStage"]
    retr = [CLASSIC[n](**p[n]).fit(b.ctx["final"]) for n in t["retrievers"]]
    ranker = SASRec(**{**p["SASRec"], "seed": seed}).fit(b.ctx["final"])
    pop = CLASSIC["RecentPopular"](**p["RecentPopular"]).fit(b.ctx["final"])
    return TwoStage(retr, ranker, pop, n_cand=t["n_cand"], w_ret=t["w_ret"], w_pop=t["w_pop"])


def submission(b, model, path):
    """Top 10 for every user from the model returned by fit_final."""
    users = np.arange(b.s.n_users)
    rows = []
    for x in range(0, len(users), 1000):
        us = users[x:x + 1000]
        top, sc = model.rank(us, b.ctx["final"].X[us], with_scores=True)
        for u, t, s in zip(us, top, sc):
            rows += [(b.s.users[u], r + 1, b.s.items[i], round(float(v), 6)) for r, (i, v) in enumerate(zip(t, s))]
    df = pd.DataFrame(rows, columns=["user_id", "rank", "item_id", "score"])
    assert len(df) == 10 * b.s.n_users and not df.duplicated(["user_id", "item_id"]).any()
    df.to_csv(path, index=False)
    return df
