"""Command line: python -m rec.cli <stage> --config configs/full.json"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import constraint, forensics, graph, track
from .data import cp0_check, leakage_report, load, time_split
from .pipeline import Bench, fit_final, run_all, submission

STAGES = ["check", "graph", "models", "forensics", "graph_exp", "constraint", "submit"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--config", default="configs/full.json")
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    data, out = Path(a.data or cfg["data"]), Path(a.out or cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(cfg.get("threads", 4))
    inter, items = load(data / "interactions.csv", data / "items.csv")
    split = time_split(inter, items, cfg["val_days"], cfg["test_days"])
    b = Bench(split, items, cfg, out)
    track.init(cfg["mlflow"], cfg["experiment"])

    def show(name, df):
        df.to_csv(out / f"{name}.csv", index=False)
        print(f"\n== {name}\n{df.to_string(index=False, float_format=lambda v: f'{v:.4f}')}", flush=True)

    def best():
        return json.load(open(out / "best.json"))

    for st in STAGES if a.stage == "all" else [a.stage]:
        if st == "check":
            show("cp0", cp0_check(inter, items))
            show("leakage", leakage_report(split, len(inter)))
            print({s: len(v) for s, v in b.eval_users.items()}, "evaluated users")
        elif st == "graph":
            row, cores, comm = graph.describe(b.ctx["test"].X, b.cat_names)
            with track.run("graph_stats") as rid:
                track.log(row)
            show("graph_stats", pd.DataFrame([*row.items(), ("run_id", rid)], columns=["stat", "value"]))
            show("graph_cores", cores)
            show("graph_communities", comm)
        elif st == "models":
            _, res, tests = run_all(b)
            show("results", res)
            show("tests", tests)
        elif st == "forensics":
            r = forensics.run(inter, items)
            r.to_csv(out / "findings.csv", index=False)
            print("\n== findings\n", r.kind.value_counts().to_string())
        elif st == "graph_exp":
            p = best()
            per = pd.read_csv(out / "ndcg_per_user.csv", index_col=0)
            with track.run("lightgcn_layers", {"layers": cfg["layers"]}) as rid:
                t = graph.layer_experiment(b, p["params"]["LightGCN"], cfg["layers"], cfg["seeds"])
                for L, g in t.groupby("layers"):
                    track.mlflow.log_metrics({"ndcg": g.ndcg.mean(), "smoothness": g.smoothness.mean()}, step=int(L))
            show("layers", t.groupby("layers").mean(numeric_only=True).drop(columns="seed").reset_index().assign(run_id=rid))
            show("who_gains", graph.who_gains(b, per, ["P3alpha", "RP3beta", "LightGCN"], p["best_baseline"]))
            f = out / "findings.csv"
            bad = forensics.flagged_users(pd.read_csv(f, dtype={"id": str})) if f.exists() else []
            with track.run("without_flagged", {"n_flagged": len(bad)}) as rid:
                t = graph.without_flagged(split, bad, lambda s: Bench(s, items, cfg, out), p["params"],
                                          [p["best_baseline"], "P3alpha", "RP3beta", "LightGCN"])
                track.log({f"diff_{r.model}": r["diff"] for _, r in t.iterrows()})
            show("without_flagged", t.assign(run_id=rid, flagged=len(bad)))
        elif st == "constraint":
            c = cfg["constraint"]
            two = pickle.load(open(out / "models.pkl", "rb"))["TwoStage"][0]
            if c["group"] == "long_tail":
                pop = np.asarray(b.ctx["test"].X.sum(0)).ravel()
                order = np.argsort(-pop)
                head = order[np.cumsum(pop[order]) <= c["head_share"] * pop.sum()]
                g = np.ones(split.n_items, dtype=bool)
                g[head] = False
            else:
                col = items.drop_duplicates("item_id").set_index("item_id")[c["group"]].reindex(split.items).fillna("unknown")
                g = (col == c["value"]).values if c["kind"] == "min_group" else pd.factorize(col)[0]
            with track.run("constraint", c) as rid:
                t, _ = constraint.sweep(b, two, c["kind"], c["levels"], g)
                for n, r in t.iterrows():
                    track.mlflow.log_metrics({"ndcg": r.ndcg, "achieved": r.achieved}, step=int(n))
            show("constraint", t.assign(run_id=rid))
            print("chosen level:", constraint.choose(t, c["max_loss"]))
        elif st == "submit":
            model = fit_final(b, best())
            df = submission(b, model, out / "submission.csv")
            pickle.dump({"model": model, "users": split.users, "items": split.items}, open(out / "final_model.pkl", "wb"))
            print(f"\nsubmission.csv: {len(df)} rows, {df.user_id.nunique()} users")


if __name__ == "__main__":
    main()
