"""Baselines and random-walk models. All share fit(ctx) and score(users) -> dense scores."""
import numpy as np
import scipy.sparse as sp

from .data import DAY, matrix


class Ctx:
    """What a model may see at one stage: the history before the cutoff and nothing else."""

    def __init__(self, split, stage):
        self.s, self.stage = split, stage
        self.df = split.history(stage)
        self.now = split.cutoff(stage)
        self.X = matrix(self.df, split)


class Model:
    name = "model"

    def __init__(self, **p):
        self.p = p

    def score(self, users):
        raise NotImplementedError


class MostPopular(Model):
    """Distinct users per item over the whole history."""
    name = "MostPopular"

    def fit(self, c):
        self.v = np.asarray(c.X.sum(0)).ravel()
        return self

    def score(self, users):
        return np.tile(self.v, (len(users), 1))


class RecentPopular(Model):
    """Distinct user-item pairs, each weighted by exp decay of its latest event."""
    name = "RecentPopular"

    def fit(self, c):
        last = c.df.groupby(["u", "i"]).ts.max().reset_index()
        w = 0.5 ** ((c.now - last.ts.values) / DAY / self.p["half_life"])
        self.v = np.bincount(last.i, weights=w, minlength=c.s.n_items)
        return self

    def score(self, users):
        return np.tile(self.v, (len(users), 1))


def _keep_top(S, k):
    """Keep the k largest entries per column of a dense item-item matrix."""
    if k < S.shape[0]:
        cut = np.partition(S, -k, axis=0)[-k]
        S = np.where(S >= cut, S, 0)
    return sp.csr_matrix(S.astype(np.float32))


class ItemItem(Model):
    def score(self, users):
        r = self.X[users] @ self.S
        return np.asarray(r.todense() if sp.issparse(r) else r, dtype=np.float32)


class ItemKNN(ItemItem):
    """Cosine item neighbours with shrinkage."""
    name = "ItemKNN"

    def fit(self, c):
        X = self.X = c.X
        G = (X.T @ X).toarray()
        n = np.sqrt(np.diag(G))
        S = G / (np.outer(n, n) + self.p["shrink"] + 1e-9)
        np.fill_diagonal(S, 0)
        self.S = _keep_top(S, self.p["k"])
        return self


class EASE(ItemItem):
    """Closed-form linear autoencoder (Steck, 2019)."""
    name = "EASE"

    def fit(self, c):
        X = self.X = c.X
        G = (X.T @ X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.p["l2"]
        P = np.linalg.inv(G)
        B = -P / np.diag(P)
        np.fill_diagonal(B, 0)
        self.S = B.astype(np.float32)
        return self


class IALS(Model):
    """Implicit-feedback matrix factorization by alternating least squares (Hu et al., 2008)."""
    name = "iALS"

    def fit(self, c):
        p, X = self.p, c.X
        rng = np.random.default_rng(p.get("seed", 0))
        d = p["dim"]
        U = rng.normal(0, .1, (c.s.n_users, d))
        V = rng.normal(0, .1, (c.s.n_items, d))
        XT = X.T.tocsr()
        for _ in range(p.get("iters", 10)):
            U = self._half(X, V, p)
            V = self._half(XT, U, p)
        self.U, self.V = self._half(X, V, p), V
        return self

    @staticmethod
    def _half(X, V, p):
        base = V.T @ V + p["reg"] * np.eye(V.shape[1])
        out = np.zeros((X.shape[0], V.shape[1]))
        for r in np.flatnonzero(np.diff(X.indptr)):
            Q = V[X.indices[X.indptr[r]:X.indptr[r + 1]]]
            out[r] = np.linalg.solve(base + p["alpha"] * Q.T @ Q, (1 + p["alpha"]) * Q.sum(0))
        return out

    def score(self, users):
        return (self.U[users] @ self.V.T).astype(np.float32)


class RP3beta(ItemItem):
    """Three-step random walk user->item->user->item. beta=0 gives P3alpha."""
    name = "RP3beta"

    def fit(self, c):
        X, p = c.X, self.p
        self.X = X
        du, di = np.asarray(X.sum(1)).ravel(), np.asarray(X.sum(0)).ravel()
        Pui = sp.diags(1 / np.maximum(du, 1)) @ X
        Piu = sp.diags(1 / np.maximum(di, 1)) @ X.T
        Pui.data **= p["alpha"]
        Piu = sp.csr_matrix(Piu)
        Piu.data **= p["alpha"]
        W = (Piu @ Pui).toarray() / np.maximum(di, 1) ** p["beta"]
        np.fill_diagonal(W, 0)
        self.S = _keep_top(W, p["k"])
        return self


class P3alpha(RP3beta):
    name = "P3alpha"

    def __init__(self, **p):
        super().__init__(**{**p, "beta": 0.0})


CLASSIC = {m.name: m for m in (MostPopular, RecentPopular, ItemKNN, EASE, IALS, P3alpha, RP3beta)}
