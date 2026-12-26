"""BPR-MF and Hybrid-KG-LTR copied unchanged from exam.ipynb, to re-check their stored scores."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

interactions = pd.read_csv("data/prepared_interactions.csv")
item_features = np.load("data/item_features.npy")
n_users, n_items = interactions["user"].max() + 1, interactions["item"].max() + 1


def to_csr(df):
    return csr_matrix((np.ones(len(df), dtype=np.float64), (df["user"], df["item"])), shape=(n_users, n_items))


class BPRMFModel:
    def __init__(self, dim=32, lr=0.05, reg=0.005, epochs=35, seed=2026):
        self.dim, self.lr, self.reg, self.epochs, self.seed = dim, lr, reg, epochs, seed

    def fit(self, tr):
        rng = np.random.default_rng(self.seed)
        U = rng.normal(0.0, 0.1, size=(n_users, self.dim))
        V = rng.normal(0.0, 0.1, size=(n_items, self.dim))
        pos_u, pos_i = tr["user"].to_numpy(), tr["item"].to_numpy()
        n_pos = len(pos_u)
        user_pos = tr.groupby("user")["item"].agg(set).to_dict()

        for _ in range(self.epochs):
            perm = rng.permutation(n_pos)
            u_s, i_s = pos_u[perm], pos_i[perm]
            j_s = rng.integers(0, n_items, size=n_pos)
            for idx in range(n_pos):
                up = user_pos[u_s[idx]]
                while j_s[idx] in up:
                    j_s[idx] = int(rng.integers(0, n_items))
            for s in range(0, n_pos, 512):
                ub, ib, jb = u_s[s:s+512], i_s[s:s+512], j_s[s:s+512]
                uv, iv, jv = U[ub], V[ib], V[jb]
                sig = 1.0 / (1.0 + np.exp(np.clip(np.sum(uv * (iv - jv), axis=1, keepdims=True), -30, 30)))
                np.add.at(U, ub, self.lr * (sig * (iv - jv) - self.reg * uv))
                np.add.at(V, ib, self.lr * (sig * uv - self.reg * iv))
                np.add.at(V, jb, self.lr * (-sig * uv - self.reg * jv))
        self.pred = U @ V.T
        return self

    def score(self, users):
        return self.pred[users]



class FixedHybridKGLTRModel:
    def __init__(self, reg=10.0, hub_penalty=0.05, seed=2026):
        self.reg = reg
        self.hub_penalty = hub_penalty
        self.seed = seed
        self.weights = None

    def _compute_signals(self, X):
        # 1) EASE yapısal benzerlik (köşegen=0)
        G = X.T @ X + self.reg * np.eye(n_items)
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        np.fill_diagonal(B, 0.0)
        S_ease = X @ B

        # 2) Saf 2-hop Bipartite PPR (self-loop 0.15*X sızıntısı kaldırıldı)
        deg_u = np.maximum(X.sum(axis=1, keepdims=True), 1.0)
        deg_i = np.maximum(X.sum(axis=0, keepdims=True), 1.0)
        S_ppr = (X / deg_u) @ (X.T / deg_i.T) @ X
        S_ppr = np.where(X > 0, 0.0, S_ppr)

        # 3) MiniLM öğe-öğe anlamsal benzerlik yayılımı (köşegen=0)
        W_sem = item_features @ item_features.T
        np.fill_diagonal(W_sem, 0.0)
        S_sem = X @ W_sem

        # Kullanıcı bazlı (görülmemiş öğeler üzerinde) z-skor normalizasyonu
        def unseen_znorm(M):
            mask = (X == 0)
            m_unseen = np.where(mask, M, np.nan)
            mu = np.nanmean(m_unseen, axis=1, keepdims=True)
            sd = np.maximum(np.nanstd(m_unseen, axis=1, keepdims=True), 1e-8)
            return (M - mu) / sd

        return unseen_znorm(S_ease), unseen_znorm(S_ppr), unseen_znorm(S_sem)

    def calibrate_on_valid(self, tr, va):
        X_tr = to_csr(tr).toarray()
        Z_ease, Z_ppr, Z_sem = self._compute_signals(X_tr)

        rng = np.random.default_rng(self.seed)
        pos_u, pos_i = va["user"].to_numpy(), va["item"].to_numpy()
        neg_u = np.repeat(pos_u, 5)
        neg_i = rng.integers(0, n_items, size=len(neg_u))
        seen_set = set(zip(tr["user"], tr["item"])) | set(zip(pos_u, pos_i))
        keep = [idx for idx, (u, i) in enumerate(zip(neg_u, neg_i)) if (u, i) not in seen_set]
        neg_u, neg_i = neg_u[keep], neg_i[keep]

        all_u = np.concatenate([pos_u, neg_u])
        all_i = np.concatenate([pos_i, neg_i])
        y = np.concatenate([np.ones(len(pos_u)), np.zeros(len(neg_u))])

        X_ltr = np.column_stack([Z_ease[all_u, all_i], Z_ppr[all_u, all_i], Z_sem[all_u, all_i]])
        ridge = Ridge(alpha=10.0, positive=True).fit(X_ltr, y)
        self.weights = ridge.coef_ / (ridge.coef_.sum() + 1e-12)
        return self

    def fit(self, tr):
        X = to_csr(tr).toarray()
        Z_ease, Z_ppr, Z_sem = self._compute_signals(X)
        w0, w1, w2 = self.weights if self.weights is not None else (0.85, 0.05, 0.10)
        raw_score = w0 * Z_ease + w1 * Z_ppr + w2 * Z_sem

        # Popülerlik hub dengelemesi (Coverage & Gini iyileştirmesi)
        pop_freq = np.bincount(tr["item"], minlength=n_items) / len(tr)
        pen = pop_freq / (pop_freq.max() + 1e-12)
        self.pred = raw_score - self.hub_penalty * pen[None, :]
        return self

    def score(self, users):
        return self.pred[users]

