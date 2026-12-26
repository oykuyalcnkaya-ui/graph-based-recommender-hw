"""Shared by all section files: data, models, ranking and metrics.

One row = one artwork (the thing a visitor is looking at), one column = one context card.
own[a, c]    True if card c is linked to artwork a in our graph (14,015 links)
gain[a, c]   relevance: log2(1 + Wikipedia reader clicks from the artwork's article to the card's article);
             for artworks nobody clicked from, 1 / log2(2 + link position in the article)
clickable    True if both have an article in a shared Wikipedia language (only these can be recommended in the test)
clicks       monthly clicks, December 2025 to November 2026
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "project"))
import ablation_study as ab  # noqa: E402  project file: card loading, depth fit, variety rule
import final_model_v2 as v2  # noqa: E402  project file: the final model

K, SEED = 10, 2026
SMOKE = bool(os.environ.get("SMOKE"))      # set by make_smoke.sh: fewer training steps, to test the code quickly
DISC = 1 / np.log2(np.arange(2, K + 2))

# ---------------------------------------------------------------- data
cards = ab.load_cards(HERE / "data" / "cards.csv")
index = ab.Index(cards)
_z = np.load(HERE / "data" / "reader_click_labels.npz")
artworks, card_ids = list(_z["artworks"]), list(_z["cards"])
A = {q: i for i, q in enumerate(artworks)}
C = {q: j for j, q in enumerate(card_ids)}
nA, nC = len(artworks), len(card_ids)
gain = np.zeros((nA, nC), np.float32)
gain[tuple(_z["gain_i"])] = _z["gain_v"]
clicks = np.zeros((12, nA, nC), np.float32)
clicks[tuple(_z["clicks_i"])] = _z["clicks_v"]
clickable = np.unpackbits(_z["clickable"])[: nA * nC].reshape(nA, nC).astype(bool)
own = np.zeros((nA, nC), bool)
own[cards.artwork_qid.map(A), cards.context_qid.map(C)] = True
_info = cards.drop_duplicates("context_qid").set_index("context_qid")
card_name = [_info.context_label[c] for c in card_ids]

# A card's type depends on the artwork: Rembrandt is the Artist of The Night Watch but an influence elsewhere.
# type_of[a, c] is the type of the link; a card that is not linked to the artwork gets its most common type.
type_names = sorted(cards.relation_type.unique())
_T = {t: i for i, t in enumerate(type_names)}
_usual = cards.groupby("context_qid").relation_type.agg(lambda s: s.value_counts().index[0])
type_of = np.tile([_T[_usual[c]] for c in card_ids], (nA, 1))
type_of[cards.artwork_qid.map(A), cards.context_qid.map(C)] = cards.relation_type.map(_T)

# split by artwork: the project's fixed tuning half and test half; the baselines use 1/5 of the tuning half to validate
TUNING = np.array([A[a] for a in _z["tuning"]])
TEST = np.array([A[a] for a in _z["test"]])
_q = np.random.default_rng(SEED).permutation(TUNING)
VALID, TRAIN = np.sort(_q[: len(_q) // 5]), np.sort(_q[len(_q) // 5:])


# ---------------------------------------------------------------- final model
def click_weights(rows):
    """Mean relative clicks of each card type on the given artworks, scaled so the top type gets 1."""
    k = own[rows] & clickable[rows]
    best = np.where(k, gain[rows], 0).max(1, keepdims=True)
    use = (best[:, 0] > 0) & (k.sum(1) >= 3)
    g, k, t = (gain[rows] / np.maximum(best, 1e-9))[use], k[use], type_of[rows][use]
    w = {name: float(g[k & (t == i)].mean()) for i, name in enumerate(type_names)}
    return {name: x / max(w.values()) for name, x in w.items()}


def final_scores(cfg=v2.FINAL_V2, level=1.0):
    """Stage 1 + 2: every artwork's linked cards in the final model's order (0 = not linked)."""
    prior, S = v2.final_prior_v2(cards, cfg), np.zeros((nA, nC))
    col = cards.context_qid.map(C).to_numpy()
    for a in index.arts:
        order = ab.recommend_all(index, a, prior, cfg, ab.lam_of(cfg, 0), level)
        S[A[a], col[order]] = len(order) - np.arange(len(order))
    return S


def fill_scores(train=TUNING):
    """Random-walk scores between 0 and 0.5: they only decide cards placed after the linked ones."""
    s = fit_random_walk(train)
    return (s - s.min(1, keepdims=True)) / (np.ptp(s, 1)[:, None] + 1e-12) * 0.5


# ---------------------------------------------------------------- baselines (tuned settings as defaults)
def links_and_clicks(train, weight, links=own):
    """Training matrix: all artwork-card links, plus the clicks of the training artworks only."""
    X = links.astype(float).copy()
    X[train] += weight * gain[train] / np.maximum(gain[train].max(1, keepdims=True), 1e-9)
    return X


def fit_random_walk(train, weight=10, alpha=1.5, beta=0.6, links=own):
    X = links_and_clicks(train, weight, links)
    to_card = (X / np.maximum(X.sum(1, keepdims=True), 1e-9)) ** alpha
    to_art = (X.T / np.maximum(X.sum(0)[:, None], 1e-9)) ** alpha
    W = (to_art @ to_card) / np.maximum(X.sum(0), 1e-9) ** beta
    np.fill_diagonal(W, 0)
    return links @ W


def fit_ease(train, weight=3, lam=1):
    X = links_and_clicks(train, weight)
    P = np.linalg.inv(X.T @ X + lam * np.eye(nC))
    B = -P / np.diag(P)
    np.fill_diagonal(B, 0)
    return own @ B


def fit_itemknn(train, weight=3000, k=10, shrink=3000):
    X = links_and_clicks(train, weight)
    n = np.sqrt((X**2).sum(0))
    S = (X.T @ X) / (np.outer(n, n) + shrink + 1e-9)
    np.fill_diagonal(S, 0)
    if k < nC:
        S = np.where(S >= -np.sort(-S, 0)[k - 1], S, 0)
    return own @ S


def fit_ials(train, weight=30, dim=96, reg=10, conf=1, iters=10, graded=False):
    """graded=False: every link or click has target 1 (version of 23 December). graded=True: more clicks, higher target."""
    X = links_and_clicks(train, weight)
    V = np.random.default_rng(SEED).normal(0, 0.1, (nC, dim))

    def goal(X):
        return X / (1 + weight) if graded else X > 0

    def solve(F, X):
        E = np.einsum("nd,ne->nde", F, F).reshape(len(F), -1)
        lhs = F.T @ F + ((conf * X) @ E).reshape(-1, dim, dim) + reg * np.eye(dim)
        return np.linalg.solve(lhs, ((goal(X) * (1 + conf * X)) @ F)[:, :, None])[:, :, 0]

    for _ in range(iters):
        U = solve(V, X)
        V = solve(U, X.T)
    return U @ V.T


def fit_popular(train, months=None):
    """months=None: all clicks; months=m: only the last m months (RecentPopular)."""
    if months is None:
        c = (gain[train] / np.maximum(gain[train].max(1, keepdims=True), 1e-9)).sum(0)
    else:
        m = np.log2(1 + clicks[12 - months:][:, train].sum(0))
        c = (m / np.maximum(m.max(1, keepdims=True), 1e-9)).sum(0)
    return np.tile(c, (nA, 1))


def fit_lightgcn(train, weight=10, layers=2, dim=64, lr=0.01, l2=1e-4, steps=20 if SMOKE else 180, seed=SEED, links=own):
    import torch
    F = torch.nn.functional
    torch.manual_seed(seed)
    X = links_and_clicks(train, weight, links)
    M = torch.tensor(X, dtype=torch.float32)
    N = M.sum(1).clamp(min=1e-9).rsqrt()[:, None] * M * M.sum(0).clamp(min=1e-9).rsqrt()
    U = torch.nn.Parameter(torch.randn(nA, dim) * 0.1)
    V = torch.nn.Parameter(torch.randn(nC, dim) * 0.1)
    opt = torch.optim.Adam([U, V], lr)
    a, c = np.nonzero(X)
    p, rng = X[a, c] / X[a, c].sum(), np.random.default_rng(seed)

    def spread():
        u, v = U, V
        su, sv = u, v
        for _ in range(layers):
            u, v = N @ v, N.T @ u
            su, sv = su + u, sv + v
        return su / (layers + 1), sv / (layers + 1)

    for _ in range(steps):
        k, neg = rng.choice(len(a), 4096, p=p), torch.tensor(rng.integers(0, nC, 4096))
        art, pos = torch.tensor(a[k]), torch.tensor(c[k])
        u, v = spread()
        diff = (u[art] * v[pos]).sum(1) - (u[art] * v[neg]).sum(1)
        loss = -F.logsigmoid(diff).mean() + l2 * (U[art].pow(2).sum() + V[pos].pow(2).sum() + V[neg].pow(2).sum()) / 4096
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        u, v = spread()
        return (u @ v.T).numpy()


# ---------------------------------------------------------------- ranking and metrics
def top10(S, rows, linked_first=False, only_clickable=True):
    """Ten best cards for each artwork in `rows`, from the whole catalogue."""
    s = S[rows].astype(float)
    s = s + np.random.default_rng(0).random(s.shape) * 1e-9      # fixed tie-break
    if linked_first:                                             # chosen on validation for every baseline except EASE
        s = (s - s.min(1, keepdims=True)) / (np.ptp(s, 1)[:, None] + 1e-12) + 10 * own[rows]
    if only_clickable:
        s[~clickable[rows]] = -1e9
    return np.argsort(-s, 1)[:, :K]


def capped_top10(S, rows, cap, only_clickable=True):
    """Business rule: at most `cap` cards of one type in a list."""
    out = []
    for a in rows:
        s = np.where(clickable[a], S[a], -1e9) if only_clickable else S[a]
        used, chosen = np.zeros(len(type_names), int), []
        for c in np.argsort(-s):
            if used[type_of[a, c]] < cap:
                chosen.append(c)
                used[type_of[a, c]] += 1
            if len(chosen) == K:
                break
        out.append(chosen)
    return np.array(out)


def evaluate(lists, rows):
    """Recall, NDCG and MRR at 10, one value per artwork."""
    g, ideal = np.take_along_axis(gain[rows], lists, 1), -np.sort(-gain[rows], 1)[:, :K]
    hit = g > 0
    return pd.DataFrame(dict(recall=hit.sum(1) / (gain[rows] > 0).sum(1), ndcg=(g * DISC).sum(1) / (ideal * DISC).sum(1),
                             mrr=np.where(hit.any(1), 1 / (hit.argmax(1) + 1), 0)))


def variety(lists, rows):
    """Entropy of the card types in a list, in bits."""
    p = [np.unique(type_of[a, r], return_counts=True)[1] / len(r) for a, r in zip(rows, lists)]
    return np.array([-(x * np.log2(x)).sum() for x in p])


def bootstrap(x, n=5000):
    i = np.random.default_rng(SEED).integers(0, len(x), (n, len(x)))
    return np.percentile(np.asarray(x)[i].mean(1), [2.5, 97.5])


def sign_flip_p(d, n=10000):
    d = np.asarray(d)
    s = np.random.default_rng(SEED).choice([-1, 1], (n, len(d)))
    return ((np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-15).sum() + 1) / (n + 1)
