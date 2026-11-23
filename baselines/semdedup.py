"""Budget-controlled SemDeDup (Abbas et al., 2023) on an embedding release (paper Sec. 4.2).

    python -m baselines.semdedup --embeddings EMB --out OUT --fractions 0.01

EMB is an embedding release with one or several rows per tile (`embedding`,
`grid_cell`, `timestamp`, `product_id`), e.g. Major-TOM/Core-S2L2A-UniverSat
(one row per tile) or Major-TOM/Core-S2RGB-DINOv2 (one row per 224 px crop).
The rows of a tile are mean-pooled into one fp16 embedding, cached in OUT/cache.

Tiles are clustered with k-means (K = N/200, at most 50,000, on a sample of at
most --sample_size tiles); inside each cluster they are ordered from the most
atypical (farthest from the centroid) to the most typical, and each tile is
scored by its maximum cosine similarity to a higher-priority tile. The score
does not depend on the budget, so keeping round(f x N) tiles is a single
quantile cut (ties at the cut are kept). N is the number of tiles in the cache.

k-means draws its initialisation from the device's random generator and runs
with deterministic GPU kernels, so a keep-list is reproduced exactly on the same
device type and precision. Matrix products run in fp16 on GPU and in fp32 on CPU
unless --precision fp16.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from geoselect import keeplists
from geoselect.embeddings import ensure_cache, open_field
from geoselect.semdedup import _max_prev, kmeans


def scores(X, seed=42, device="cpu", dtype=None, kmeans_iters=20, sample_size=4_000_000, batch=100_000):
    """SemDeDup redundancy of every row of X (N x D): lower = more distinct, -inf = first of its cluster."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    dtype = dtype or (torch.float16 if torch.device(device).type == "cuda" else torch.float32)
    N = X.shape[0]
    k = min(min(50_000, max(1, N // 200)), N)

    def unit(rows):
        return F.normalize(torch.from_numpy(np.array(rows)).to(device).float(), p=2, dim=1)

    sample = np.sort(np.random.choice(N, min(N, sample_size), replace=False))
    centroids = kmeans(unit(X[sample]).to(dtype), k, kmeans_iters, batch, generator)

    assign = np.empty(N, dtype=np.int64)
    to_centroid = np.empty(N, dtype=np.float32)
    for s in tqdm(range(0, N, batch), desc="assign", mininterval=10):
        sim, lab = (unit(X[s:s + batch]).to(dtype) @ centroids.t()).max(dim=1)
        assign[s:s + batch] = lab.cpu().numpy()
        to_centroid[s:s + batch] = (1.0 - sim.float()).cpu().numpy()

    order = np.argsort(assign, kind="stable")
    starts = np.searchsorted(assign[order], np.arange(k))
    ends = np.searchsorted(assign[order], np.arange(k), side="right")
    out = np.full(N, -np.inf, dtype=np.float32)
    for c in tqdm(range(k), desc="clusters", mininterval=10):
        members = order[starts[c]:ends[c]]
        if members.size <= 1:
            continue
        members = members[np.argsort(to_centroid[members])[::-1]]       # most atypical first
        x = unit(X[np.sort(members)])
        inv = np.argsort(np.argsort(members, kind="stable"), kind="stable")
        out[members] = _max_prev(x[torch.as_tensor(inv, device=device)]).cpu().numpy()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings", required=True, help="embedding parquet shards (file, directory or glob)")
    p.add_argument("--out", required=True)
    p.add_argument("--fractions", default="0.01", help="comma-separated budgets, as fractions of the tiles")
    p.add_argument("--name", default="semdedup", help="keep-lists are OUT/<name>_<fraction>.parquet")
    p.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto",
                   help="k-means / assignment precision; auto = fp16 on GPU, fp32 on CPU")
    p.add_argument("--sample_size", type=int, default=4_000_000, help="tiles sampled for k-means")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # Deterministic GPU reductions: k-means centroid sums otherwise depend on the order of atomic adds.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

    meta, field_path = ensure_cache(args.embeddings, os.path.join(args.out, "cache"), args.device)
    n = len(meta)
    dtype = {"auto": None, "fp16": torch.float16, "fp32": torch.float32}[args.precision]
    s = scores(open_field(field_path, n), args.seed, args.device, dtype, sample_size=args.sample_size)
    srt = np.sort(s)

    def keep(f):
        m = int(round(f * n))
        return np.flatnonzero(s <= srt[m - 1]) if m > 0 else np.flatnonzero(np.isneginf(s))

    fractions = [float(f) for f in args.fractions.split(",") if f.strip()]
    keeplists.write(args.out, args.name, meta, [(f, keep(f)) for f in fractions], n)


if __name__ == "__main__":
    main()
