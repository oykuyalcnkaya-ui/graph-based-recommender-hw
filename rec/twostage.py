"""Stage 1 retrieves 200 candidates by rank fusion; stage 2 re-ranks them to 10."""
import numpy as np

from .models import Model


def _masked(scores, seen):
    s = np.array(scores, dtype=np.float32, copy=True)
    r, c = seen.nonzero()
    s[r, c] = -np.inf
    return s


def ranks(scores):
    order = np.argsort(-scores, axis=1, kind="stable")
    r = np.empty_like(order)
    np.put_along_axis(r, order, np.arange(scores.shape[1])[None], 1)
    return r


def zscore(s, cand):
    v = np.take_along_axis(s, cand, 1)
    return (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-9)


class TwoStage(Model):
    """retrievers: fitted models fused by reciprocal rank. ranker: fitted SASRec.

    Final score = z(ranker) + w_ret * z(retrieval) + w_pop * z(recent popularity),
    computed inside the candidate set only.
    """
    name = "TwoStage"

    def __init__(self, retrievers, ranker, pop, n_cand=200, w_ret=1.0, w_pop=0.0, rrf=60):
        super().__init__(n_cand=n_cand, w_ret=w_ret, w_pop=w_pop, rrf=rrf)
        self.retrievers, self.ranker, self.pop = retrievers, ranker, pop

    def candidates(self, users, seen):
        f = sum(1 / (self.p["rrf"] + ranks(_masked(m.score(users), seen))) for m in self.retrievers)
        f = _masked(f, seen)
        k = min(self.p["n_cand"], f.shape[1])
        c = np.argpartition(-f, k - 1, axis=1)[:, :k]
        return c, f

    def parts(self, users, seen):
        """Candidates plus the three z-scored signals (cached by the tuner, shown by explain.py)."""
        c, f = self.candidates(users, seen)
        f = np.where(np.isfinite(f), f, 0)
        out = {"retrieval": zscore(f, c), "popularity": zscore(self.pop.score(users), c)}
        if self.ranker is not None:
            out["ranker"] = zscore(self.ranker.score(users), c)
        return c, out

    def combine(self, z):
        s = self.p["w_ret"] * z["retrieval"] + self.p["w_pop"] * z["popularity"]
        return s + z["ranker"] if "ranker" in z else s

    def rank(self, users, seen, k=10, with_scores=False):
        c, z = self.parts(users, seen)
        s = self.combine(z)
        o = np.argsort(-s, axis=1, kind="stable")[:, :k]
        top = np.take_along_axis(c, o, 1)
        return (top, np.take_along_axis(s, o, 1)) if with_scores else top
