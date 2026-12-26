"""6. Submission: writes submission.csv, or explains one artwork's ten cards.

python 6_submission.py                  writes and checks submission.csv
python 6_submission.py --user Q45585    explains The Starry Night
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is
import argparse

from common import *  # noqa: E402

FILE = HERE / "data" / "submission.csv"


def write():
    S = final_scores() + fill_scores()
    lists = capped_top10(S, range(nA), cap=2, only_clickable=False)
    t = pd.DataFrame(dict(user_id=np.repeat(artworks, K), rank=np.tile(np.arange(1, K + 1), nA),
                          item_id=np.array(card_ids)[lists].ravel(), score=np.take_along_axis(S, lists, 1).ravel().round(4)))
    t.to_csv(FILE, index=False)
    ok = (t.groupby("user_id").item_id.nunique() == K) & t.item_id.isin(card_ids).groupby(t.user_id).all()
    print(f"{FILE.name}: {len(t):,} rows; {ok.sum():,} of {nA:,} artworks have ten different valid cards")
    print(f"Lists with at least one filled card: {(~np.take_along_axis(own, lists, 1)).any(1).mean():.0%}")


def explain(qid):
    if qid not in A:
        raise SystemExit(f"{qid} is not one of the {nA:,} artworks")
    if not FILE.exists():
        write()
    cfg = v2.FINAL_V2
    prior, lam = v2.final_prior_v2(cards, cfg), ab.lam_of(cfg, 0)
    rows = {cards.context_qid[r]: r for r in index.rows[qid]}
    seen, repeats = {}, {}
    for r in ab.recommend_all(index, qid, prior, cfg, lam, 1.0):
        kind = cards.relation_type[r]
        repeats[r] = seen.get(kind, 0)
        seen[kind] = repeats[r] + 1
    print(f"{cards[cards.artwork_qid == qid].artwork_label.iloc[0]} ({qid})")
    print(f"score = {lam:.2f} x card score + {1 - lam:.2f} x depth fit - {cfg['gamma_div']} per earlier card of the same type\n")
    t = pd.read_csv(FILE)
    for x in t[t.user_id == qid].itertuples():
        name, kind = card_name[C[x.item_id]], type_names[type_of[A[qid], C[x.item_id]]]
        if x.item_id not in rows:
            print(f"{x.rank:2d}. {name} [{kind}]: not linked to this artwork, filled by the random walk")
            continue
        r = rows[x.item_id]
        c = cards.loc[r]
        depth = 0 if c.generic_hub else np.exp(-((c.layer - 1) ** 2) / (2 * cfg["sigma_l"] ** 2))
        total = lam * prior[r] + (1 - lam) * depth - cfg["gamma_div"] * repeats[r]
        print(f"{x.rank:2d}. {name} [{c.relation_type}]: {total:+.2f} = card score {prior[r]:.2f} (text {c.S_text_norm:.2f}, "
              f"graph {c.S_PPR_norm:.2f}, click weight {v2.TYPE_W[c.relation_type]:.2f}), depth fit {depth:.2f}, repeats {repeats[r]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--user", help="artwork ID, for example Q45585")
    a = p.parse_args()
    explain(a.user) if a.user else write()
