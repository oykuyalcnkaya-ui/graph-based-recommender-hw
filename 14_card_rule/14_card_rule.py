"""14. Business rule on the main model: at most c cards of one type in a list, for c = 2 to 9 and without a rule.

python 14_card_rule.py valid 2026    trains one seed without the validation artworks (the three seeds can run in parallel)
python 14_card_rule.py report        chooses the limit on validation and measures it on test

How the limit is chosen, fixed before running: the strictest limit whose loss on validation stays under 5% of the
NDCG@10, even at the low end of the 95% confidence interval. This is the same criterion as in folder 5. The rule is used
in submission.csv only if the test loss passes the same check. A limit of 1 is impossible: there are only seven types.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

import track  # noqa: E402
from main_model import *  # noqa: E402

MAX_LOSS = 0.05
CAPS = range(2, 10)


def one_seed(seed):
    S, _ = fit_main(VALID, TRAIN, seed)
    np.savez_compressed(track.OUT / f"scores_valid_{seed}.npz", main=S.astype(np.float32))


def measure(scores, rows, split):
    """One line per limit. `change` is against the lists without a rule, on the same artworks."""
    free = [top10(S, rows) for S in scores]
    base = np.mean([evaluate(x, rows).ndcg for x in free], 0)
    out = []
    for cap in (*CAPS, 0):                                                          # 0 = no rule
        lists = [capped_top10(S, rows, cap) for S in scores] if cap else free
        assert all(len(r) == K for x in lists for r in x)
        ndcg = np.mean([evaluate(x, rows).ndcg for x in lists], 0)
        lo, hi = bootstrap(ndcg - base)
        most = np.array([[np.bincount(type_of[a, r]).max() for a, r in zip(rows, x)] for x in lists])
        same = np.mean([[len(set(p) & set(q)) / K for p, q in zip(x, y)] for x, y in zip(lists, free)])
        out.append(dict(split=split, limit=cap, ndcg=ndcg.mean(), change=(ndcg - base).mean(), ci_low=lo, ci_high=hi, p=sign_flip_p(ndcg - base),
                        recall=np.mean([evaluate(x, rows).recall.mean() for x in lists]), diversity=np.mean([variety(x, rows).mean() for x in lists]),
                        types=np.mean([[len(set(type_of[a, r])) for a, r in zip(rows, x)] for x in lists]),
                        obey_2=(most <= 2).mean(), largest=most.mean(), same_cards=same, holds=-lo <= MAX_LOSS * base.mean()))
    return pd.DataFrame(out)


def report():
    valid = measure([np.load(track.OUT / f"scores_valid_{s}.npz")["main"] for s in SEEDS], VALID, "validation")
    chosen = valid[valid.holds & (valid.limit > 0)].limit.min()
    test = measure([np.load(track.OUT / f"scores_{s}.npz")["main"] for s in SEEDS], TEST, "test")
    t = pd.concat([valid, test])
    t["run"] = [track.log(f"rule_{r.split}_{r.limit or 'none'}", {k: v for k, v in r._asdict().items() if k not in ("Index", "split")}) for r in t.itertuples()]
    t.to_csv(track.OUT / "card_rule.csv", index=False)
    print(t.round(4).to_string(index=False))
    row = test[test.limit == chosen].iloc[0]
    run = track.log("rule_chosen", dict(limit=chosen, change=row.change, ci_low=row.ci_low, holds=row.holds))
    print(f"\nChosen on validation: at most {chosen} cards of one type. On test the loss passes the same check: {row.holds}. run {run}")
    free = [top10(np.load(track.OUT / f"scores_{s}.npz")["main"], TEST) for s in SEEDS]
    share = np.mean([(type_of[a, r] == i).mean() for x in free for a, r in zip(TEST, x) for i in [type_names.index("CulturalInfluence")]])
    print(f"Share of influence cards in the lists without a rule: {share:.0%}; in the graph: {(type_of[own] == type_names.index('CulturalInfluence')).mean():.0%}")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "valid":
        one_seed(int(sys.argv[2]))
    elif len(sys.argv) > 1 and sys.argv[1] == "report":
        report()
    else:
        for s in SEEDS:
            one_seed(s)
        report()
