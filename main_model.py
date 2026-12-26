"""Main model: a two-tower network finds 200 candidate cards, then boosted trees re-rank them and keep ten.

Stage 1  score(a, c) = artwork vector . card vector + card bias, over the whole catalogue
         artwork tower: average ID vector and average text vector of its linked cards, one average per card type
         card tower:    ID vector + card type + card text + number of linked artworks
         loss: softmax over the catalogue; targets are the links (all artworks) and the clicks (training artworks)
Stage 2  gradient-boosted trees predict the relative clicks of each candidate from FEATURES. They learn from
         scores that never saw the clicks of the artwork in question (five-fold cross-fitting).
"""
import os

import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import TfidfVectorizer

from common import *

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 2)))
N_CAND = 200
SEEDS = (2026, 2027, 2028)
TOWER = dict(dim=64, hidden=128, dropout=0.3, lr=0.003, l2=1e-4, epochs=150, link_weight=1.0, use_text=True, use_id=True)
TREES = dict(max_leaf_nodes=15, min_samples_leaf=50, max_iter=100, learning_rate=0.05, l2_regularization=5.0, max_features=0.7, early_stopping=False)
if SMOKE:
    SEEDS, TOWER["epochs"] = SEEDS[:1], 40


def card_text(dim=64):
    """LSA vectors of the card texts. They hold no click information."""
    text = [str(_info_text.get(c, "")) for c in card_ids]
    X = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, stop_words="english", min_df=2).fit_transform(text)
    X = TruncatedSVD(dim, random_state=SEED).fit_transform(X)
    return (X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9)).astype(np.float32)


_info_text = cards.drop_duplicates("context_qid").set_index("context_qid").summary_card.to_dict()
TEXT = card_text()
_usual_type = np.array([np.bincount(type_of[own[:, c], c], minlength=len(type_names)).argmax() for c in range(nC)])
# links[t][a, c] = 1 / (number of linked cards of type t) if c is linked to a with type t
_links = np.stack([(own & (type_of == t)).astype(np.float32) for t in range(len(type_names))])
_links /= np.maximum(_links.sum(2, keepdims=True), 1)
_degree = np.log1p(own.sum(0)).astype(np.float32)[:, None] / 5


class TwoTower(torch.nn.Module):
    def __init__(self, dim, hidden, dropout, use_text, use_id, **_):
        super().__init__()
        nT, self.use_text, self.use_id = len(type_names), use_text, use_id
        self.id_vec = torch.nn.Embedding(nC, dim)
        self.type_vec = torch.nn.Embedding(nT, 16)
        torch.nn.init.normal_(self.id_vec.weight, std=0.05)
        n_id, n_text = dim * use_id, TEXT.shape[1] * use_text
        mlp = lambda n: torch.nn.Sequential(torch.nn.Linear(n, hidden), torch.nn.ReLU(), torch.nn.Dropout(dropout), torch.nn.Linear(hidden, dim))
        self.art_tower, self.card_tower = mlp(nT * (n_id + n_text)), mlp(n_id + n_text + 16 + 1)
        self.bias = torch.nn.Linear(16 + 1, 1)
        self.scale = torch.nn.Parameter(torch.tensor(2.0))
        for name, x in dict(text=TEXT, links=_links, degree=_degree, kind=_usual_type).items():
            self.register_buffer(name, torch.tensor(x))

    def forward(self):
        card = torch.cat([self.id_vec.weight] * self.use_id + [self.text] * self.use_text, 1)
        art = torch.cat([L @ card for L in self.links], 1)
        side = torch.cat([self.type_vec(self.kind), self.degree], 1)
        norm = torch.nn.functional.normalize
        u, v = norm(self.art_tower(art), dim=1), norm(self.card_tower(torch.cat([card, side], 1)), dim=1)
        return self.scale.exp() * u @ v.T + self.bias(side).squeeze(1)


def fit_two_tower(train, seed=SEED, labels=None, **changes):
    """Scores for every artwork and card. Clicks are read only for the artworks in `train`."""
    cfg, labels = dict(TOWER, **changes), gain if labels is None else labels
    torch.manual_seed(seed)
    model = TwoTower(**cfg)
    opt = torch.optim.AdamW(model.parameters(), cfg["lr"], weight_decay=cfg["l2"])
    share = lambda X: torch.tensor((X / np.maximum(X.sum(1, keepdims=True), 1e-9)).astype(np.float32))
    train = train[labels[train].sum(1) > 0]
    link_target, click_target = share(own.astype(float)), share(labels[train])
    blocked = torch.tensor(~clickable[train])          # cards without a shared article can never be clicked
    for _ in range(cfg["epochs"]):
        model.train()
        s = model()
        loss = -(link_target * s.log_softmax(1)).sum(1).mean() * cfg["link_weight"]
        loss = loss - (click_target * s[train].masked_fill(blocked, -1e4).log_softmax(1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        S = model().numpy()
    fit_two_tower.parameters = sum(p.numel() for p in model.parameters())
    return S


def candidates(tower, n=N_CAND, only_clickable=True):
    """Stage 1: True for the n best cards of each artwork."""
    s = np.where(clickable, tower, -1e9) if only_clickable else tower
    keep = np.zeros((nA, nC), bool)
    np.put_along_axis(keep, np.argsort(-s, 1)[:, :n], True, 1)
    return keep & (clickable if only_clickable else True)


def scale01(S, keep):
    """Min-max within each artwork's candidates."""
    lo, hi = np.where(keep, S, np.inf).min(1, keepdims=True), np.where(keep, S, -np.inf).max(1, keepdims=True)
    return np.where(keep, (S - lo) / (hi - lo + 1e-9), 0)


def pair_column(name):
    """A column of the card file as an artwork x card matrix; empty where the card is not linked."""
    M = np.full((nA, nC), np.nan, np.float32)
    M[cards.artwork_qid.map(A), cards.context_qid.map(C)] = cards[name]
    return M


FEATURES = {
    "two-tower score": ["tower"],
    "project model": ["project"],
    "text similarity": ["text", "text_raw"],
    "graph closeness": ["ppr", "ppr_raw", "walk"],
    "link and depth": ["linked", "layer", "era"],
    "card type": ["type"],
    "popularity": ["clicks_elsewhere", "card_links", "artwork_links"],
}
NAMES = [n for group in FEATURES.values() for n in group]
_fixed = dict(text=pair_column("S_text_norm"), text_raw=pair_column("S_text"), ppr=pair_column("S_PPR_norm"),
              ppr_raw=pair_column("S_PPR"), layer=pair_column("layer"), era=pair_column("jfactor"), linked=own, type=type_of,
              card_links=np.tile(own.sum(0), (nA, 1)), artwork_links=np.tile(own.sum(1)[:, None], (1, nC)))


def project_scores(train):
    """The project's final model with its click weights learned from `train` only."""
    saved = dict(v2.TYPE_W)
    v2.TYPE_W.update(click_weights(train))
    S = final_scores()
    v2.TYPE_W.update(saved)
    return S


def candidate_table(rows, train, seed, only_clickable=True, n=N_CAND, **tower_cfg):
    """Stage 1 for `rows`, using the clicks of `train` only. Returns row and column numbers and the feature table."""
    tower = fit_two_tower(train, seed, **tower_cfg)
    keep = candidates(tower, n, only_clickable)
    full = dict(_fixed, tower=scale01(tower, keep), project=scale01(project_scores(train), own & keep),
                walk=fill_scores(train), clicks_elsewhere=fit_popular(train))
    r, c = np.nonzero(keep[rows])
    a = np.asarray(rows)[r]
    return tower, a, c, np.stack([full[name][a, c].astype(np.float32) for name in NAMES], 1)


def training_table(train, seed, folds=2 if SMOKE else 5, **kw):
    """Stage 2 training rows. Each fold's artworks get stage 1 scores from a model that did not see their clicks."""
    X, y = [], []
    for held in np.array_split(np.random.default_rng(seed).permutation(train), folds):
        _, a, c, x = candidate_table(np.sort(held), np.setdiff1d(train, held), seed, **kw)
        X.append(x)
        y.append(gain[a, c] / np.maximum(gain[a].max(1), 1e-9))
    return np.concatenate(X), np.concatenate(y)


def fit_trees(X, y, seed, drop=(), **changes):
    """`drop` names feature groups to leave out."""
    use = [i for i, n in enumerate(NAMES) if not any(n in FEATURES[g] for g in drop)]
    trees = HistGradientBoostingRegressor(random_state=seed, **dict(TREES, **changes)).fit(X[:, use], y)
    return lambda x: trees.predict(x[:, use])


def as_matrix(a, c, score):
    """Artwork x card scores; cards that are not candidates get -9."""
    S = np.full((nA, nC), -9.0)
    S[a, c] = score
    return S


def fit_main(rows, train, seed=SEED, only_clickable=True, **kw):
    """Main model, both stages. Returns final scores and two-tower scores."""
    predict = fit_trees(*training_table(train, seed, **kw), seed)
    tower, a, c, x = candidate_table(rows, train, seed, only_clickable, **kw)
    return as_matrix(a, c, predict(x)), tower
