"""8. Main model on the test artworks: three seeds, three hypotheses (docs/hypotheses.md), cost, and all baselines.

python 8_main_model.py seed 2026     trains one seed (run the three seeds in parallel if you like)
python 8_main_model.py report        compares everything once all seeds are done
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import time  # noqa: E402

import track  # noqa: E402
from main_model import *  # noqa: E402


def explain_rows(S, a, c, x, trees, n=20):
    """For the n best cards of every artwork: how much the score drops when a feature group gets a typical value."""
    keep = (np.argsort(np.argsort(-S, 1), 1) < n)[a, c]
    typical, x, t = np.nanmedian(x, 0), x[keep], pd.DataFrame(dict(artwork=a[keep], card=c[keep]))
    t["score"] = trees(x)
    for group, names in FEATURES.items():
        y = x.copy()
        y[:, [NAMES.index(n) for n in names]] = typical[[NAMES.index(n) for n in names]]
        t[group] = t.score - trees(y)
    return t


def one_seed(seed):
    """Scores of the full model and its ablations for every artwork, saved in runs/."""
    t0 = time.time()
    X, y = training_table(TUNING, seed)
    trees = fit_trees(X, y, seed)
    tower, a, c, x = candidate_table(TEST, TUNING, seed)
    t1 = time.time()
    full = as_matrix(a, c, trees(x))
    ms = (time.time() - t1) / len(TEST) * 1000
    keep = candidates(tower)
    out = dict(main=full, H2=np.where(keep, tower, -99), H3=as_matrix(a, c, fit_trees(X, y, seed, drop=["two-tower score"])(x)))
    for group in list(FEATURES)[1:]:
        out["no " + group] = as_matrix(a, c, fit_trees(X, y, seed, drop=[group])(x))
    out["H1"], no_text = fit_main(TEST, TUNING, seed, use_text=False)
    # same models, whole catalogue and every artwork, for submission.csv
    _, a, c, x = candidate_table(np.arange(nA), TUNING, seed, only_clickable=False)
    out["all"] = as_matrix(a, c, trees(x))
    explain_rows(out["all"], a, c, x, trees).to_csv(track.OUT / f"explain_{seed}.csv.gz", index=False)
    np.savez_compressed(track.OUT / f"scores_{seed}.npz", **{k: v.astype(np.float32) for k, v in out.items()})
    rel = gain[TEST] > 0
    recall = lambda k: ((rel & k[TEST]).sum(1) / rel.sum(1)).mean()
    m = evaluate(top10(full, TEST), TEST).mean()
    r = track.log(f"main_seed_{seed}", dict(m, recall_200=recall(keep), recall_200_no_text=recall(candidates(no_text)),
                  train_seconds=t1 - t0, rerank_ms=ms, parameters=fit_two_tower.parameters), dict(TOWER, **TREES, seed=seed))
    print(f"seed {seed}: NDCG@10 {m.ndcg:.4f}, recall@200 {recall(keep):.3f}, trained in {t1 - t0:.0f} s, run {r}")


def report():
    runs = [np.load(track.OUT / f"scores_{s}.npz") for s in SEEDS]
    seeds = lambda name: [top10(r[name], TEST) for r in runs]
    linked = lambda S: [top10(S, TEST, True)]
    own_model = final_scores() + fill_scores()
    lists = {
        "MostPopular": linked(fit_popular(TUNING)),
        "RecentPopular": linked(fit_popular(TUNING, months=9)),
        "ItemKNN": linked(fit_itemknn(TUNING)),
        "EASE": [top10(fit_ease(TUNING), TEST)],
        "MF, graded targets": linked(fit_ials(TUNING, graded=True, **MF)),
        "MF, clicks as yes or no": linked(fit_ials(TUNING)),
        "RP3beta": linked(fit_random_walk(TUNING)),
        "LightGCN": [top10(fit_lightgcn(TUNING, seed=s), TEST, True) for s in SEEDS],
        "Project model": [top10(own_model, TEST)],
        "Main": seeds("main"),
    }
    lists["Project model, two per type"] = [capped_top10(own_model, TEST, 2)]     # our own business rule
    lists |= {k: seeds(k) for k in runs[0].files if k.startswith(("H", "no "))}
    per, table = {}, []
    for name, runs_ in lists.items():
        ms = [evaluate(x, TEST) for x in runs_]
        m = sum(ms) / len(ms)
        lo, hi = bootstrap(m.ndcg)
        per[name] = m.ndcg.to_numpy()
        row = dict(m.mean(), ci_low=lo, ci_high=hi, seed_sd=np.std([z.ndcg.mean() for z in ms], ddof=1) if len(ms) > 1 else 0,
                   coverage=np.mean([len(np.unique(x)) / nC for x in runs_]), diversity=np.mean([variety(x, TEST).mean() for x in runs_]))
        table.append(dict(method=name, **row, run=track.log("result_" + name.replace(" ", "_"), row)))
    table = pd.DataFrame(table)
    table.to_csv(track.OUT / "results.csv", index=False)
    pd.DataFrame(per, index=[artworks[a] for a in TEST]).to_csv(track.OUT / "ndcg_per_artwork.csv")
    print(table.round(3).to_string(index=False))
    best = max(list(per)[:8], key=lambda k: per[k].mean())
    tests = [("main", best), ("main", "Project model")] + [("hypothesis", h) for h in ("H1", "H2", "H3")]
    tests += [("feature group", k) for k in per if k.startswith("no ")]
    rows = []
    for family, other in tests:
        d = per["Main"] - per[other]
        lo, hi = bootstrap(d)
        rows.append(dict(family=family, against=other, difference=d.mean(), ci_low=lo, ci_high=hi, p=sign_flip_p(d)))
    t = pd.DataFrame(rows)
    for _, g in t.groupby("family"):
        p = g.p.sort_values()
        t.loc[p.index, "p_holm"] = np.minimum(np.maximum.accumulate(p * np.arange(len(p), 0, -1)), 1)
    t["run"] = [track.log(f"test_{r.against}".replace(" ", "_"), dict(difference=r.difference, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, p_holm=r.p_holm))
                for r in t.itertuples()]
    t.to_csv(track.OUT / "tests.csv", index=False)
    print("\nMain model minus the other model, NDCG@10:\n" + t.round(4).to_string(index=False))


MF = dict(weight=100, dim=192, reg=3)      # best on validation (8a_tuning.py)
if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "seed":
        one_seed(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        for s in SEEDS:
            one_seed(s)
        report()
