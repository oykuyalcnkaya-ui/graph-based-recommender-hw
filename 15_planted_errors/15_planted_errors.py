"""15. Forensics test: we plant errors in a copy of our data and count how many our checks find.

These are our own planted errors, not the instructor's changes (we never got a changed copy). The files in data/ are not
touched. The five checks and their limits were written and committed before the first run. Each round plants new errors:

  click jump     one month of an artwork gets 3, 5, 10 or 20 times its clicks
  double card    one card is split over two IDs; the second ID has a shorter text and, half of the time, another name
  wrong type     a card gets another type, for example an artist marked as a genre
  wrong link     a random card is linked to an artwork
  copied artwork a second artwork with the same cards (one left out) and nearly the same clicks
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the main folder, where common.py is

from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

import track  # noqa: E402
from common import *  # noqa: E402

ROUNDS = range(1 if SMOKE else 5)
COUNTS = {"click jump": 20, "double card": 20, "wrong type": 20, "wrong link": 30, "copied artwork": 10}
_text = cards.drop_duplicates("context_qid").set_index("context_qid").summary_card.fillna("").to_dict()
ORIGINAL = dict(kind=np.where(own, type_of, -1), clicks=clicks, name=list(card_name), text=[_text[c] for c in card_ids])   # kind -1 = no link


# ---------------------------------------------------------------- the checks: they see only the data, not what was planted
def usual_type(kind):
    return np.array([np.bincount(k[k >= 0], minlength=len(type_names)).argmax() for k in kind.T])


def check_jumps(d):
    """Best month at least 5 times the usual month and at least 100 clicks (same check as in script 13)."""
    m = d["clicks"].sum(2)
    return set(np.flatnonzero((m.max(0) >= 5 * np.maximum(np.median(m, 0), 1)) & (m.max(0) >= 100)))


def words(d):
    return TfidfVectorizer(sublinear_tf=True, stop_words="english").fit_transform(d["text"])


def check_doubles(d):
    """Two IDs with the same name, or with nearly the same text (cosine 0.9)."""
    name = pd.Series([re.sub(r"[^a-z0-9]+", " ", n.lower()).strip() for n in d["name"]])
    X = words(d)
    near = (X @ X.T).tocoo()
    return set(np.flatnonzero(name.duplicated(keep=False))) | {i for i, j, v in zip(near.row, near.col, near.data) if i != j and v >= 0.9}


def check_types(d):
    """A text classifier that never saw the card is sure (0.8) of another type and gives the card's own type under 0.05."""
    y, long = usual_type(d["kind"]), np.array([len(t.split()) >= 8 for t in d["text"]])
    k = np.flatnonzero(long)
    p = cross_val_predict(LogisticRegression(C=10, max_iter=500), words(d)[k], y[k], cv=5, method="predict_proba")
    names = np.unique(y[k])
    mine = p[np.arange(len(k)), np.searchsorted(names, y[k])]
    return set(k[(mine < 0.05) & (p.max(1) > 0.8)])


def check_links(d):
    """The card never appears together with the artwork's other cards elsewhere, and its text is among the 5% least similar to them."""
    L = (d["kind"] >= 0).astype(float)
    a, c = np.nonzero(L)
    n = L.sum(0)
    w = 1 / np.log(2 + n)                                                          # oil paint and similar cards count less
    together = (L.T @ L) * (1 - np.eye(len(n)))
    common = np.array([(together[j] * L[i] > 1).sum() for i, j in zip(a, c)])      # 1 = only in this artwork
    X = words(d)
    total = (L * w) @ X
    sim = np.array([X[j].multiply(total[i] - w[j] * X[j].toarray()[0]).sum() / (np.linalg.norm(total[i] - w[j] * X[j].toarray()[0]) + 1e-9) for i, j in zip(a, c)])
    bad = (n[c] >= 2) & (common == 0) & (sim <= np.quantile(sim, 0.05))
    return set(zip(a[bad], c[bad]))


def check_copies(d):
    """Two artworks share 90% of their cards (at least 5) and their clicks have the same pattern (cosine 0.98, 100 clicks)."""
    L, t = (d["kind"] >= 0).astype(float), d["clicks"].sum(0)
    both = L @ L.T
    jac = both / (L.sum(1)[:, None] + L.sum(1) - both)
    v = t / np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
    pair = (jac >= 0.9) & (both >= 5) & (v @ v.T >= 0.98) & (t.sum(1) >= 100) & (t.sum(1)[:, None] >= 100)
    np.fill_diagonal(pair, False)
    return set(np.flatnonzero(pair.any(1)))


CHECKS = {"click jump": check_jumps, "double card": check_doubles, "wrong type": check_types, "wrong link": check_links, "copied artwork": check_copies}


# ---------------------------------------------------------------- planting
def plant(seed, already):
    """A changed copy of the data and the list of what was changed. Artworks and cards that a check already flags are left alone."""
    rng = np.random.default_rng(seed)
    kind, clk, name, text = ORIGINAL["kind"].copy(), ORIGINAL["clicks"].copy(), list(ORIGINAL["name"]), list(ORIGINAL["text"])
    key, detail = {}, []
    pick = lambda pool, n: rng.choice(np.setdiff1d(pool, []), n, replace=False)
    month = clk.sum(2)
    pool = [a for a in np.flatnonzero(month.sum(0) >= 300) if a not in already["click jump"]]
    key["click jump"] = set(pick(pool, COUNTS["click jump"]))
    for i, a in enumerate(sorted(key["click jump"])):
        m, times = rng.choice(np.flatnonzero(month[:, a] > 0)), (3, 5, 10, 20)[i % 4]
        clk[m, a] *= times
        detail.append(("click jump", a, f"{times} times"))
    # copied artworks: new rows at the end
    pool = [a for a in np.flatnonzero((month.sum(0) >= 100) & (own.sum(1) >= 8)) if a not in already["copied artwork"] and a not in key["click jump"]]
    source, key["copied artwork"] = pick(pool, COUNTS["copied artwork"]), set()
    for a in source:
        k = kind[a].copy()
        k[rng.choice(np.flatnonzero(k >= 0))] = -1
        kind = np.vstack([kind, k])
        clk = np.concatenate([clk, (clk[:, a] * rng.uniform(0.9, 1.1, clk[:, a].shape)).round()[:, None]], 1)
        key["copied artwork"].add(len(kind) - 1)
        detail.append(("copied artwork", len(kind) - 1, "copy"))
    # wrong links and wrong types, on different cards
    usual = usual_type(ORIGINAL["kind"])
    key["wrong link"] = set()
    while len(key["wrong link"]) < COUNTS["wrong link"]:
        a, c = rng.integers(nA), rng.integers(nC)
        if kind[a, c] < 0 and gain[a, c] == 0:
            kind[a, c] = usual[c]
            key["wrong link"].add((a, c))
            detail.append(("wrong link", (a, c), "card with one artwork" if own[:, c].sum() == 1 else "card with more artworks"))
    has_text = [c for c in range(nC) if len(text[c].split()) >= 8 and c not in already["wrong type"] and c not in already["double card"]]
    key["wrong type"] = set(pick(has_text, COUNTS["wrong type"]))
    for c in key["wrong type"]:
        kind[kind[:, c] >= 0, c] = rng.choice([t for t in range(len(type_names)) if t != usual[c]])
        detail.append(("wrong type", c, type_names[usual[c]]))
    # double cards: new columns at the end
    pool = [c for c in has_text if own[:, c].sum() >= 4 and c not in key["wrong type"]]
    key["double card"] = set()
    for i, c in enumerate(pick(pool, COUNTS["double card"])):
        rows = np.flatnonzero(kind[:, c] >= 0)
        moved = rng.choice(rows, len(rows) // 2, replace=False)
        col = np.full(len(kind), -1)
        col[moved], kind[moved, c] = kind[moved, c], -1
        kind = np.column_stack([kind, col])
        new = np.zeros((*clk.shape[:2], 1), clk.dtype)
        new[:, moved, 0], clk[:, moved, c] = clk[:, moved, c], 0
        clk = np.concatenate([clk, new], 2)
        name.append(name[c] if i % 2 else name[c] + " (art)")
        w = text[c].split()
        text.append(" ".join(w[: max(5, int(len(w) * 0.7))]))
        key["double card"].add(kind.shape[1] - 1)
        detail.append(("double card", kind.shape[1] - 1, "same name" if i % 2 else "other name"))
    return dict(kind=kind, clicks=clk, name=name, text=text), key, detail


if __name__ == "__main__":
    already = {k: f(ORIGINAL) for k, f in CHECKS.items()}
    show = lambda k, x: f"{card_name[x[1]]} -> {x[0]}" if k == "wrong link" else artworks[x] if k in ("click jump", "copied artwork") else f"{card_name[x]} ({card_ids[x]})"
    for k, s in already.items():
        print(f"Our own data, {k}: {len(s)} flags. " + "; ".join(show(k, x) for x in sorted(s)[:12]))
    rows, details = [], []
    for r in ROUNDS:
        d, key, detail = plant(SEED + r, already)
        flags = {k: f(d) for k, f in CHECKS.items()}
        for k in CHECKS:
            hit = flags[k] & key[k]
            partner = set() if k not in ("double card", "copied artwork") else flags[k] - already[k] - key[k]
            extra = flags[k] - key[k] - already[k]
            rows.append(dict(round=r, kind=k, planted=len(key[k]), found=len(hit), new_false_alarms=len(extra) if not partner else max(0, len(extra) - len(hit)), flagged_before=len(already[k])))
        details += [dict(round=r, kind=k, how=h, found=x in flags[k]) for k, x, h in detail]
    t = pd.DataFrame(rows).groupby("kind", sort=False)[["planted", "found", "new_false_alarms", "flagged_before"]].agg(
        dict(planted="sum", found="sum", new_false_alarms="sum", flagged_before="first")).reset_index()
    t["share_found"] = t.found / t.planted
    t.to_csv(track.OUT / "planted_errors.csv", index=False)
    print(f"\nSum of {len(ROUNDS)} rounds\n{t.round(3).to_string(index=False)}")
    h = pd.DataFrame(details).groupby(["kind", "how"], sort=False).found.agg(["size", "mean"]).reset_index()
    h.to_csv(track.OUT / "planted_errors_detail.csv", index=False)
    print("\n" + h.round(2).to_string(index=False))
    print("run", track.log("planted_errors", {f"{x.kind}_{m}".replace(" ", "_"): getattr(x, m) for x in t.itertuples() for m in ("planted", "found", "new_false_alarms", "flagged_before")}, dict(COUNTS, rounds=len(ROUNDS))))
