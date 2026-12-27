"""Explains the main model's ten cards for one artwork.

python explain.py --user Q45585          artwork ID (the user_id column of submission.csv)
python explain.py --user "The Starry Night"  or its title, or a part of it
"""
import argparse

import track
from common import *

p = argparse.ArgumentParser()
p.add_argument("--user", required=True, help="artwork ID or a part of its title")
q = p.parse_args().user
title = cards.drop_duplicates("artwork_qid").set_index("artwork_qid").artwork_label
if q not in A:
    hits = title[title.str.contains(q, case=False, regex=False)]
    exact = title[title.str.lower() == q.lower()]
    hits = exact if len(exact) == 1 else hits
    if len(hits) != 1:
        raise SystemExit("\n".join(["No artwork found." if hits.empty else "Several artworks match, choose an ID:"] + [f"  {i}  {t}" for i, t in hits.items()]))
    q = hits.index[0]
a = A[q]
files = sorted(track.OUT.glob("explain_*.csv.gz"))
t = pd.concat(pd.read_csv(f) for f in files)
t = t[t.artwork == a].groupby("card").agg(lambda s: s.sum() / len(files)).drop(columns="artwork")
sub = pd.read_csv(track.OUT / "submission_smoke.csv" if SMOKE else HERE / "submission.csv")
sub = sub[sub.user_id == q]
part = "test artwork, its clicks were never used for training" if a in TEST else "tuning artwork, its clicks were used for training" if a in TUNING else "no click label"
print(f"{title[q]} ({q}): {own[a].sum()} linked cards, {part}")
print("Score = predicted clicks compared with the artwork's most clicked card (1 = as many clicks).")
print("Reasons = how much the score falls if that information is replaced by a typical value.\n")
sentence = cards[cards.artwork_qid == q].set_index("context_qid").relation_sentence.dropna()
print("Rule: at most two cards of one type in a list.\n")
for r in sub.itertuples():
    c = C[r.item_id]
    how = "linked" if own[a, c] else "not linked, found by the two-tower network"
    print(f"{r.rank:2d}. {card_name[c]} [{type_names[type_of[a, c]]}, {how}]  score {r.score:.2f}")
    if c in t.index:
        why = t.loc[c].drop("score").sort_values(ascending=False)
        print("      " + ", ".join(f"{k} {v:+.2f}" for k, v in why.items() if abs(v) >= 0.005) if (why.abs() >= 0.005).any() else "      no single reason stands out")
    if r.item_id in sentence.index:
        print(f"      {sentence[r.item_id]}")
    if a in TEST and gain[a, c] > 0:
        print("      readers did open this card's article" if clicks[:, a, c].sum() > 0 else "      the artwork's article links to it")
skipped = [c for c in t.sort_values("score", ascending=False).index if card_ids[c] not in set(sub.item_id) and t.score[c] > sub.score.min()][:5]
if skipped:
    print("\nLeft out by the rule: " + ", ".join(f"{card_name[c]} [{type_names[type_of[a, c]]}] {t.score[c]:.2f}" for c in skipped))
