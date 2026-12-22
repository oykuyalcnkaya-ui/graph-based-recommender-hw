"""SASRec / gSASRec and LightGCN in PyTorch (CPU)."""
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import sequences
from .models import Model


class _SAS(nn.Module):
    def __init__(self, n, d, L, blocks, heads, drop):
        super().__init__()
        self.item = nn.Embedding(n + 1, d, padding_idx=n)
        self.pos = nn.Embedding(L, d)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, blocks, enable_nested_tensor=False)
        self.norm, self.drop = nn.LayerNorm(d), nn.Dropout(drop)
        nn.init.normal_(self.item.weight, std=0.02)
        self.L, self.n = L, n
        self.register_buffer("mask", torch.triu(torch.ones(L, L, dtype=torch.bool), 1))

    def forward(self, x):
        n = x.shape[1]
        h = self.item(x) + self.pos(torch.arange(n))
        return self.norm(self.enc(self.drop(h), mask=self.mask[:n, :n]))


class SASRec(Model):
    """Self-attention over the user's sequence.

    loss='bce' with neg=1 is the original SASRec. loss='gbce' with more negatives
    is gSASRec (Petrov & Macdonald, 2023), where t calibrates the positive term.
    shuffle=True destroys the order of each history (ablation).
    """
    name = "SASRec"

    def _pad(self, seqs):
        n = self.net.n
        L = min(self.p["max_len"], max(1, max(map(len, seqs))))
        x = torch.full((len(seqs), L), n, dtype=torch.long)
        for r, s in enumerate(seqs):
            if len(s):
                s = s[-L:]
                x[r, :len(s)] = torch.as_tensor(np.asarray(s))
        return x

    def fit(self, c, on_epoch=None):
        p = self.p
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        n = c.s.n_items
        self.net = _SAS(n, p["dim"], p["max_len"], p["blocks"], p["heads"], p["dropout"])
        self.seqs = sequences(c.df, c.s.n_users)
        if p.get("shuffle"):
            self.seqs = [list(rng.permutation(s)) if len(s) > 1 else s for s in self.seqs]
        tr = [s for s in self.seqs if len(s) > 1]
        size = np.array([min(len(s), p["max_len"]) for s in tr])
        opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"])
        K = p["neg"]
        a = K / max(n - 1, 1)
        t = p.get("t", 0.75) if p["loss"] == "gbce" else 0.0
        beta = a * (t * (1 - 1 / a) + 1 / a)
        t0 = time.time()
        for ep in range(p["epochs"]):
            self.net.train()
            # batches of similar length, in random order: less padding, same data per epoch
            order = np.argsort(size + rng.random(len(tr)), kind="stable")
            for b in rng.permutation(np.arange(0, len(order), p["batch"])):
                S = [tr[j] for j in order[b:b + p["batch"]]]
                x, y = self._pad([s[-p["max_len"] - 1:-1] for s in S]), self._pad([s[-p["max_len"] - 1:][1:] for s in S])
                h = self.net(x)
                m = y != n
                h, y = h[m], y[m]
                E = self.net.item.weight
                pos = (h * E[y]).sum(-1)
                if K <= 8:  # own negatives for every position
                    neg = torch.randint(0, n, (len(y), K))
                    ns = torch.einsum("bd,bkd->bk", h, E[neg])
                else:  # one shared set per batch: same expectation, far cheaper on a CPU
                    neg = torch.randint(0, n, (K,))[None]
                    ns = h @ E[neg[0]].T
                ns = ns.masked_fill(neg == y[:, None], -1e4)
                loss = (-beta * F.logsigmoid(pos) + F.softplus(ns).sum(-1)).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            if on_epoch and on_epoch(ep + 1, self):
                break
        self.train_seconds = time.time() - t0
        self.n_params = sum(q.numel() for q in self.net.parameters())
        return self

    @torch.no_grad()
    def score(self, users):
        self.net.eval()
        out = []
        for b in range(0, len(users), 512):
            S = [self.seqs[u] for u in users[b:b + 512]]
            h = self.net(self._pad(S))
            last = torch.as_tensor([max(min(len(s), self.net.L) - 1, 0) for s in S])
            out.append(h[torch.arange(len(S)), last] @ self.net.item.weight[:-1].T)
        return torch.cat(out).numpy()


class LightGCN(Model):
    """Linear propagation over the normalized user-item graph, BPR loss (He et al., 2020)."""
    name = "LightGCN"

    def fit(self, c, on_epoch=None):
        p = self.p
        torch.manual_seed(p["seed"])
        rng = np.random.default_rng(p["seed"])
        X = c.X.tocoo()
        nu, ni = c.s.n_users, c.s.n_items
        du, di = np.asarray(c.X.sum(1)).ravel(), np.asarray(c.X.sum(0)).ravel()
        w = 1 / np.sqrt(du[X.row] * di[X.col])
        idx = np.vstack([np.r_[X.row, X.col + nu], np.r_[X.col + nu, X.row]])
        self.A = torch.sparse_coo_tensor(torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(np.r_[w, w], dtype=torch.float32),
                                         (nu + ni, nu + ni)).coalesce().to_sparse_csr()
        self.nu = nu
        self.E = nn.Parameter(torch.randn(nu + ni, p["dim"]) * 0.1)
        opt = torch.optim.Adam([self.E], lr=p["lr"])
        U, I = torch.as_tensor(X.row, dtype=torch.long), torch.as_tensor(X.col, dtype=torch.long)
        t0 = time.time()
        for ep in range(p["epochs"]):
            perm = torch.as_tensor(rng.permutation(len(U)))
            for b in range(0, len(U), p["batch"]):
                j = perm[b:b + p["batch"]]
                u, i, neg = U[j], I[j], torch.as_tensor(rng.integers(0, ni, len(j)))
                Z = self.propagate()
                zu = Z[u]
                gap = (zu * Z[nu + i]).sum(-1) - (zu * Z[nu + neg]).sum(-1)
                reg = (self.E[u] ** 2 + self.E[nu + i] ** 2 + self.E[nu + neg] ** 2).sum() / len(j)
                loss = F.softplus(-gap).mean() + p["l2"] * reg
                opt.zero_grad()
                loss.backward()
                opt.step()
            if on_epoch and on_epoch(ep + 1, self):
                break
        self.train_seconds = time.time() - t0
        self.n_params = self.E.numel()
        return self

    def propagate(self):
        z, out = self.E, self.E
        for _ in range(self.p["layers"]):
            z = self.A @ z
            out = out + z
        return out / (self.p["layers"] + 1)

    @torch.no_grad()
    def score(self, users):
        Z = self.propagate()
        return (Z[torch.as_tensor(np.asarray(users))] @ Z[self.nu:].T).numpy()

    @torch.no_grad()
    def smoothness(self, sample=2000, seed=0):
        """Mean cosine similarity between random node pairs at the last layer: 1 = fully over-smoothed."""
        z = self.E
        for _ in range(self.p["layers"]):
            z = self.A @ z
        z = z[z.norm(dim=1) > 1e-8]
        g = torch.Generator().manual_seed(seed)
        a, b = torch.randint(0, len(z), (2, sample), generator=g)
        return float(F.cosine_similarity(z[a], z[b]).mean())
