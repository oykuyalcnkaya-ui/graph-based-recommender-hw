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


def stage_layers():
    """LightGCN at each depth. Needs its own stage because it is the slowest part."""
    p, c, lay = params(), STAGE["test"].c, []
    for L in (1, 2, 3, 4, 6, 8):
        for s in SEEDS:
            m = LightGCN(**{**p["LightGCN"], "layers": L}, seed=s).fit(c)
            lay.append((L, s, score_lists(lists(m, "test"), "test")[0]["ndcg@10"], m.smoothness()))
            print(lay[-1], flush=True)
    lay = pd.DataFrame(lay, columns=["layers", "seed", "ndcg", "alike"])
    lay.to_csv(OUT / "layers_by_seed.csv", index=False)
    lay.groupby("layers")[["ndcg", "alike"]].mean().to_csv(OUT / "layers.csv")


def stage_extras():
    rows, per, P = pickle.load(open(OUT / "test.pkl", "rb"))
    p, c = params(), STAGE["test"].c
    out = {}
    u = STAGE["test"].users

    # ---- graph
    names = meta.relation_type.values
    g, cores, comm = describe(ctx(inter).X, names)
    with track.run("graph", {}) as rid:
        track.log(g)
        lay = pd.read_csv(OUT / "layers.csv", index_col=0)
        for L, r in lay.iterrows():
            track.mlflow.log_metrics({"ndcg_by_depth": r.ndcg, "similarity_by_depth": r.alike}, step=int(L))
    out["graph"] = {**g, "run": rid[:8]}
    cores.to_csv(OUT / "cores.csv", index=False)
    comm.to_csv(OUT / "communities.csv", index=False)
    print(json.dumps(out["graph"], default=float, indent=0), "\n", comm.head(8), "\n", lay)

    # ---- who gains from graph models; errors by group
    deg = full.groupby("user").size().reindex(u)
    pop = np.bincount(full.item, minlength=NI)
    order = np.argsort(-pop)
    head = np.zeros(NI, bool)
    head[order[:round(.2 * NI)]] = True
    hist = pd.cut(deg, [0, 7, 13, 99], labels=["light (up to 7)", "medium (8-13)", "heavy (14+)"]).astype(str)
    big = prov.set_index("user").title.reindex(u)
    big = big.where(big == "self portrait", "other titles")
    gr = []
    for gname, lab in (("history", hist), ("artwork title", big)):
        for v in sorted(lab.unique()):
            k = lab.index[lab == v]
            for a in ("LightGCN", "RP3beta", "Main model"):
                for b0 in ("EASE", "ItemKNN"):
                    gr.append(dict(group=gname, value=v, users=len(k), model=a, versus=b0, ndcg=per[a].ndcg[k].mean(), **M.paired(per[a].ndcg[k], per[b0].ndcg[k], n=2000)))
    gr = pd.DataFrame(gr)
    gr["p_holm"] = M.holm(gr.p_perm)
    gr.to_csv(OUT / "groups.csv", index=False)
    print(gr.round(4).to_string())
    main = Main(P[0], p["Main"]).fit(c)
    top = pd.DataFrame(lists(main, "test"), index=u)
    hit = test.assign(hit=[i in set(top.loc[x]) for x, i in zip(test.user, test.item)], head=head[test.item], type=meta.relation_type.values[test.item])
    print(hit.groupby("head").hit.agg(["mean", "size"]), hit.groupby("type").hit.agg(["mean", "size"]))
    hit.groupby("type").hit.agg(["mean", "size"]).to_csv(OUT / "errors_by_type.csv")
    out["hit_head"], out["hit_tail"] = hit[hit["head"]].hit.mean(), hit[~hit["head"]].hit.mean()

    # ---- forensics on our own file (no issued copy exists)
    with track.run("forensics", {}) as rid:
        prof = inter.groupby("user").item.apply(lambda x: tuple(sorted(x)))
        size = prof.map(prof.value_counts())
        t = prov.set_index("user").title
        flagged = prof.index[prof.duplicated()]
        F = dict(comments_as_users=len(prov), titles=t.nunique(), self_portrait_users=int((t == "self portrait").sum()),
                 duplicate_rows=int(inter.duplicated().sum()), users_in_identical_groups=int((size > 1).sum()), identical_groups=int((prof.value_counts() > 1).sum()),
                 repeats_flagged=len(flagged))
        rem = pd.read_csv("/mnt/project-files/influence_cards/results/removed_cards.csv")
        kg = pd.read_csv("/mnt/project-files/uploads/hearth/1f68d93e-167a-4bb9-baae-b4b672d9338e", usecols=["artwork_qid", "artwork_label", "context_qid", "relation_type"])
        ci = meta[meta.relation_type == "CulturalInfluence"].context_qid
        bad = set(rem.context_qid)
        good = set(pd.read_csv("/mnt/project-files/demo/backend/data/phase1_phase2_clean_1200artworks.csv", usecols=["context_qid"]).context_qid)
        F["influence_cards"] = len(ci)
        F["influence_card_rows_share"] = inter.item.isin(meta.item[meta.relation_type == "CulturalInfluence"]).mean()
        F["cards_gone_from_fixed_data"] = int((~meta.context_qid.isin(good)).sum())
        F["rows_on_gone_cards"] = inter.item.isin(meta.item[~meta.context_qid.isin(good)]).mean()
        track.log(F)
        # refit without repeated profiles, compare on the same remaining users
        cl = full[~full.user.isin(flagged)]
        cc = ctx(cl)
        keep = np.array([x for x in u if x not in set(flagged)])
        tt = test[test.user.isin(keep)]
        seen = STAGE["test"].seen
        fl = []
        for n, f in (("EASE", lambda q: EASE(**p["EASE"]).fit(q)), ("RP3beta", lambda q: RP3beta(**p["RP3beta"]).fit(q)), ("LightGCN", lambda q: LightGCN(**p["LightGCN"], seed=2026).fit(q)),
                     ("Main model", lambda q: Main(parts(q, p, 2026), p["Main"]).fit(q))):
            r = []
            for q in (c, cc):
                l = tk.top_k(f(q).score, keep, seen)
                r.append((l, tk.evaluate_lists(l, keep, tt, full, NI)[1].ndcg.values))
            fl.append(dict(model=n, before=r[0][1].mean(), after=r[1][1].mean(), overlap=np.mean([len(set(a) & set(b)) / 10 for a, b in zip(r[0][0], r[1][0])]), **M.paired(r[1][1], r[0][1], n=2000)))
        fl = pd.DataFrame(fl)
        fl.to_csv(OUT / "without_flags.csv", index=False)
        track.log({f"flag_diff_{r.model.replace(' ', '_')}": r["diff"] for _, r in fl.iterrows()})
    F["run"] = rid[:8]
    out["forensics"] = F
    pd.DataFrame({"user": flagged, "comment_row": prov.set_index("user").comment_row.reindex(flagged).values}).to_csv(OUT / "flagged_users.csv", index=False)
    print(json.dumps(F, default=float), "\n", fl.round(4).to_string())
    gone = meta[~meta.context_qid.isin(good)].assign(n=lambda x: x.item.map(inter.item.value_counts()))
    print(gone.sort_values("n", ascending=False)[["context_label", "relation_type", "n"]].head(12).to_string())

    # ---- whole titles held out: no look-alike comments of the same title in training
    ho = []
    tl = prov.set_index("user").title
    fold = {x: k % 5 for k, x in enumerate(np.random.default_rng(0).permutation(tl.unique()))}
    fu = tl.map(fold)
    for k in range(5):
        hu = fu.index[fu == k]
        trn = ctx(full[~full.user.isin(hu)])
        tu = np.array([x for x in u if fu[x] == k])
        for n, m in (("MostPopular", MostPopular()), ("ItemKNN", GRID["ItemKNN"][0](**p["ItemKNN"])), ("EASE", EASE(**p["EASE"])), ("RP3beta", RP3beta(**p["RP3beta"]))):
            m.fit(trn)
            if hasattr(m, "X"):
                m.X = c.X  # the held-out users' own known cards are the only thing used about them
            ho.append(tk.evaluate_lists(tk.top_k(m.score, tu, STAGE["test"].seen), tu, test, full, NI)[1].assign(model=n))
    ho = pd.concat(ho)
    print("titles held out:", ho.groupby("model").ndcg.mean().round(4).to_dict())
    out["title_holdout"] = ho.groupby("model").ndcg.mean().to_dict()

    # ---- business rule: at most c cards of one relation type. Chosen on validation, reported on test
    pv = parts(STAGE["val"].c, p, 2026)
    ms = {"val": [Main(pv, p["Main"]).fit(STAGE["val"].c)], "test": [Main(x, p["Main"]).fit(c) for x in P]}
    sw, cap_lists = [], {}
    for st in ("val", "test"):
        us = STAGE[st].users
        base = None
        for lev in (None, 9, 8, 7, 6, 5, 4, 3, 2):
            L = []
            for m in ms[st]:
                cand, ok, _ = m.signals(us)
                s = np.take_along_axis(m.score(us), cand, 1)
                L.append(rerank(cand, s, "max_per", lev or 10, TYPE))
            r = [score_lists(x, st) for x in L]
            pu = sum(x[1].set_index("user").ndcg for x in r) / len(r)
            base = pu if base is None else base
            worst = np.array([np.bincount(TYPE[x]).max() for x in L[0]])
            sw.append(dict(split=st, cap=lev or "none", ndcg=pu.mean(), recall=np.mean([x[0]["recall@10"] for x in r]), types=np.mean([len(set(TYPE[x])) for x in L[0]]), largest=worst.mean(), obey=(worst <= (lev or 10)).mean(),
                           coverage=np.mean([x[0]["coverage@10"] for x in r]), diversity=np.mean([x[0]["ild@10"] for x in r]), **M.paired(pu, base, n=2000)))
            cap_lists[st, lev] = L
    sw = pd.DataFrame(sw)
    v = sw[(sw.split == "val")]
    okv = v[(v.cap != "none") & (-v.lo <= .05 * v.ndcg.iloc[0])]
    choice = int(okv.cap.iloc[-1])
    print(sw.round(4).to_string(), "\nchosen on validation:", choice)
    sw.to_csv(OUT / "constraint.csv", index=False)
    bk = Book()
    bk.add("Constrained", {"rule": "max cards per relation type", "cap": choice}, cap_lists["test", choice])
    out["constraint"] = {"cap": choice, "row": bk.rows[0]}

    # ---- submission: refit on every interaction
    ca = ctx(inter)
    fm = Main(parts(ca, p, 2026), p["Main"]).fit(ca)
    allu = np.arange(NU)
    sc = fm.score(allu)
    top = tk.top_k(fm.score, allu, tk.seen_matrix(inter, NU, NI))
    s = pd.DataFrame({"user_id": np.repeat(allu, 10), "rank": np.tile(np.arange(1, 11), NU), "item_id": top.ravel(), "score": np.take_along_axis(sc, top, 1).ravel().round(6)})
    known = set(zip(inter.user, inter.item))
    valid10 = s.groupby("user_id").item_id.nunique().eq(10) & (s.groupby("user_id").score.min() > -1e8)
    assert not any(k in known for k in zip(s.user_id, s.item_id))
    s.to_csv(OUT / "submission.csv", index=False)
    pickle.dump(fm, open(OUT / "final_model.pkl", "wb"))
    out["submission_valid_users"] = int(valid10.sum())
    print("users with ten valid items", int(valid10.sum()), "of", NU)
    json.dump(out, open(OUT / "extras.json", "w"), indent=1, default=float)
