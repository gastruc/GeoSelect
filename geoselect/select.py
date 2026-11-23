"""Budgeted selection from global embeddings f_i and local diversity L_i (paper Sec. 3).

All functions work on one candidate pool: ``emb`` holds its L2-normalised global embeddings
(N x D, fp32, on ``device``) and ``L`` its local diversity scores, in the same order.
"""
import numpy as np
import torch

from .semdedup import _max_prev, kmeans

VARIANTS = ("geoselect", "local_ranking", "local_filter", "local_only")


def cluster(emb, iters, generator, batch=100_000):
    """k-means with K = N/200 clusters (at most 50,000).

    Returns K, the cluster of each tile and its cosine distance to the centroid.
    """
    n = emb.shape[0]
    k = min(50_000, max(1, n // 200))
    dtype = torch.float16 if emb.is_cuda else torch.float32
    cent = kmeans(emb.to(dtype), k, iters, batch, generator).float()
    labels = np.empty(n, dtype=np.int64)
    to_centroid = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch):
        sim, lab = (emb[s:s + batch] @ cent.t()).max(1)
        labels[s:s + batch] = lab.cpu().numpy()
        to_centroid[s:s + batch] = (1 - sim).cpu().numpy()
    return k, labels, to_centroid


def max_prev_similarity(emb, labels, priority):
    """Per tile, the max cosine similarity to a tile of its cluster with a higher priority.

    -inf for the first tile of each cluster. With priority = distance to the centroid this
    is SemDeDup's redundancy m_i (Eq. 7); with priority = L_i it is 1 - G_i (Eq. 5).
    """
    out = np.full(len(labels), -np.inf, dtype=np.float32)
    order = np.lexsort((-priority, labels))
    for grp in np.split(order, np.flatnonzero(np.diff(labels[order])) + 1):
        if len(grp) > 1:
            out[grp] = _max_prev(emb[torch.as_tensor(grp, device=emb.device)]).cpu().numpy()
    return out


def robust_z(x):
    """(x - median) / (IQR / 1.349): ranks like x / IQR(x), as in Eq. 6."""
    q1, q2, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return (x - q2) / ((q3 - q1) / 1.349)


def cluster_budgets(m, labels, k, budget, seed):
    """B_c (Eq. 8): the tiles of each cluster among the ``budget`` least redundant ones.

    When the budget is smaller than the number of clusters, the clusters that get a slot
    are drawn at random.
    """
    first = np.isneginf(m)
    kept = np.zeros(len(m), dtype=bool)
    if budget < first.sum():
        tie = np.random.default_rng(seed + 1).random(len(m))
        kept[np.lexsort((tie, m))[:budget]] = True
    else:
        kept[np.argsort(m, kind="stable")[:budget]] = True
    return np.bincount(labels[kept], minlength=k)


def top_per_cluster(score, labels, quota):
    """The quota[c] highest-scoring tiles of every cluster c (sorted indices)."""
    order = np.lexsort((-score, labels))
    lab = labels[order]
    rank = np.arange(len(order)) - np.searchsorted(lab, lab, side="left")
    return np.sort(order[rank < quota[lab]])


class Selector:
    """Clusters the pool once; each call to ``select`` cuts one budget."""

    def __init__(self, emb, L, seed=42, kmeans_iters=20):
        self.emb, self.L, self.seed, self.iters = emb, np.asarray(L), seed, kmeans_iters
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.generator = torch.Generator(device=emb.device).manual_seed(seed)
        self.k, self.labels, to_centroid = cluster(emb, kmeans_iters, self.generator)
        print(f"k-means: {self.k:,} clusters over {len(self.L):,} tiles", flush=True)
        self.m = max_prev_similarity(emb, self.labels, to_centroid)          # SemDeDup redundancy
        g = 1.0 - max_prev_similarity(emb, self.labels, self.L).astype(np.float64)
        g[~np.isfinite(g)] = g[np.isfinite(g)].max()                          # most diverse of its cluster
        self.G = np.maximum(g, 1e-6)                                          # exact duplicates
        self._filtered = None

    def select(self, budget, variant="geoselect"):
        """Indices (into the pool) of the ``budget`` selected tiles."""
        if variant == "local_only":
            return np.sort(np.argsort(-self.L, kind="stable")[:budget])
        if variant == "local_filter":
            return self._local_filter(budget)
        quota = cluster_budgets(self.m, self.labels, self.k, budget, self.seed)
        score = self.L if variant == "local_ranking" else robust_z(np.log(self.G)) + robust_z(self.L)
        sel = top_per_cluster(score, self.labels, quota)
        assert len(sel) == budget, (variant, len(sel), budget)
        return sel

    def _local_filter(self, budget, keep=0.5):
        """SemDeDup on the locally most diverse half of the pool (Table 5, second row)."""
        if self._filtered is None:
            sub = np.argsort(-self.L, kind="stable")[: round(keep * len(self.L))]
            x = self.emb[torch.as_tensor(sub, device=self.emb.device)]
            _, lab, to_centroid = cluster(x, self.iters, self.generator)
            self._filtered = sub, max_prev_similarity(x, lab, to_centroid)
        sub, m = self._filtered
        return np.sort(sub[np.argsort(m, kind="stable")[:budget]])
