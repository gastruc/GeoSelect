"""SemDeDup primitives shared by GeoSelect and the baselines: seeded k-means on unit vectors, and the
maximum cosine similarity of each tile to the tiles that precede it in its cluster."""
import torch
import torch.nn.functional as F

FULL_MATRIX = 16_000    # larger clusters are scored in chunks


def compute_dtype(device):
    """fp16 on GPU; fp32 on CPU, where fp16 matrix products are two orders of magnitude slower."""
    return torch.float16 if torch.device(device).type == "cuda" else torch.float32


def kmeans(x, k, iters, batch, generator):
    """x: (N, D) unit vectors. Returns unit centroids of the same dtype."""
    N, D = x.shape
    c = x[torch.randperm(N, device=x.device, generator=generator)[:k]].clone()
    for _ in range(iters):
        labels = torch.empty(N, dtype=torch.int64, device=x.device)
        for s in range(0, N, batch):
            labels[s:s + batch] = (x[s:s + batch] @ c.t()).argmax(dim=1)
        total = torch.zeros(k, D, dtype=torch.float32, device=x.device)
        count = torch.zeros(k, dtype=torch.float32, device=x.device)
        total.scatter_add_(0, labels.unsqueeze(1).expand(-1, D), x.float())
        count.scatter_add_(0, labels, torch.ones(N, dtype=torch.float32, device=x.device))
        empty = count == 0
        if empty.any():
            total[empty] = x[torch.randint(0, N, (int(empty.sum()),), device=x.device, generator=generator)].float()
            count[empty] = 1.0
        c = F.normalize(total / count.unsqueeze(1), p=2, dim=1).to(x.dtype)
    return c


def _max_prev(x):
    """Max cosine similarity of each (priority-ordered, unit) row to any earlier row; -inf for the first."""
    C = x.shape[0]
    if C <= 1:
        return torch.full((C,), float("-inf"), device=x.device)
    j = torch.arange(C, device=x.device).unsqueeze(0)
    out = torch.full((C,), float("-inf"), device=x.device)
    for s in range(0, C, FULL_MATRIX):
        e = min(s + FULL_MATRIX, C)
        sim = (x[s:e] @ x.t()).masked_fill(torch.arange(s, e, device=x.device).unsqueeze(1) >= j, float("-inf"))
        out = torch.maximum(out, sim.max(dim=0).values)
    return out
