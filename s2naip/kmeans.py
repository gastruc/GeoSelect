"""Spherical k-means on every S2-NAIP pool image: the clustering shared by SemDeDup and GeoSelect.

    torchrun --nproc_per_node 4 -m s2naip.kmeans --work $W

Run after ``s2naip.curate merge`` on the same work dir; writes <work>/centroids.npy. Spherical Lloyd
(argmax-cosine assignment, mean of the members renormalised, empty clusters reseeded on random rows),
20 iterations, seed 42, full batch on all images. K defaults to the number of pool tiles / 200 (96,367),
i.e. Major-TOM's N / 200 counted in locations, since each S2-NAIP tile has up to 32 dates.

Each rank holds 1 / world of the pool (gid order) in fp16, on its GPU as far as it fits and in host RAM
otherwise: 4 x 80 GB GPUs and ~250 GB of RAM hold the 302M images. The last N mod world images are left
out of the fit (all of them are assigned afterwards). The initial centroids are random rows, so the result
depends on the number of processes, and the GPU summation order makes it not bit-reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .curate import read_part

D = 768
RANK = WORLD = 0
DEV = None


def log(*a):
    if RANK == 0:
        print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def init_dist():
    global RANK, WORLD, DEV
    RANK = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
    WORLD = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29500")
    DEV = torch.device("cuda", local)
    torch.cuda.set_device(DEV)
    dist.init_process_group("nccl", rank=RANK, world_size=WORLD, device_id=DEV)


class Rows:
    """This rank's rows: the first n_gpu on the GPU, the rest in host RAM (copied in per chunk)."""

    def __init__(self, gpu, host):
        self.gpu, self.host = gpu, host
        self.n_gpu = len(gpu)

    def __len__(self):
        return self.n_gpu + len(self.host)

    def chunks(self, chunk):
        for s in range(0, self.n_gpu, chunk):
            yield self.gpu[s:s + chunk]
        for s in range(0, len(self.host), chunk):
            yield self.host[s:s + chunk].to(DEV, non_blocking=True)

    def gather(self, idx):
        """Rows idx (int64 on the GPU), in that order, as one fp16 GPU tensor."""
        if not len(self.host):
            return self.gpu[idx]
        out = torch.empty(len(idx), D, dtype=torch.float16, device=DEV)
        m = idx < self.n_gpu
        out[m] = self.gpu[idx[m]]
        hi = (idx[~m] - self.n_gpu).cpu()
        out[~m] = self.host.index_select(0, hi).to(DEV, non_blocking=True)
        return out


def load_rows(W: Path, gpu_rows: int, reserve_gb: float, threads: int):
    """Pool images [rank * n_loc, (rank + 1) * n_loc) in gid order, L2-normalised fp16."""
    meta = json.loads((W / "meta.json").read_text())
    inv = pq.read_table(W / "inventory.parquet").to_pandas()
    N = meta["N"]
    n_loc = N // WORLD
    if gpu_rows <= 0:                                   # what fits next to reserve_gb of working memory
        free = torch.cuda.mem_get_info(DEV)[0]
        gpu_rows = max(0, int((free - reserve_gb * 2**30) // (D * 2)))
    t = torch.tensor([min(n_loc, gpu_rows)], device=DEV)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)            # same split on every rank
    n_gpu = int(t)
    lo, hi = RANK * n_loc, (RANK + 1) * n_loc
    xg = torch.empty(n_gpu, D, dtype=torch.float16, device=DEV)
    try:
        xh = torch.empty(n_loc - n_gpu, D, dtype=torch.float16, pin_memory=n_loc > n_gpu)
    except RuntimeError:
        xh = torch.empty(n_loc - n_gpu, D, dtype=torch.float16)
    g0, npool = inv["g0"].to_numpy(), inv["n_pool"].to_numpy()
    parts = [i for i in range(len(inv)) if npool[i] > 0 and g0[i] < hi and g0[i] + npool[i] > lo]
    w = 0
    with ThreadPoolExecutor(threads) as ex:
        for i, (e, _) in zip(parts, ex.map(lambda i: read_part(meta, i), parts)):
            e = e[max(lo - g0[i], 0):min(hi - g0[i], npool[i])]
            for s in range(0, len(e), 1 << 20):
                c = F.normalize(torch.from_numpy(np.array(e[s:s + (1 << 20)])).to(DEV).float(), dim=1).half()
                k = 0
                if w < n_gpu:                           # GPU part first, then host
                    k = min(n_gpu - w, len(c))
                    xg[w:w + k] = c[:k]
                if k < len(c):
                    xh[w + k - n_gpu:w + len(c) - n_gpu] = c[k:].cpu()
                w += len(c)
    assert w == n_loc, (w, n_loc)
    dist.barrier()
    log(f"N {N:,}: {n_loc:,} rows per rank x {WORLD}, {n_gpu:,} of them on the GPU; {N - n_loc * WORLD} left out")
    return Rows(xg, xh), meta


def initial_centroids(x, K, seed):
    """K random rows: ceil(K / world) from every rank."""
    per = -(-K // WORLD)
    g = torch.Generator(device=DEV).manual_seed(seed * 1000 + RANK)
    loc = x.gather(torch.randperm(len(x), device=DEV, generator=g)[:per]).float()
    parts = [torch.empty_like(loc) for _ in range(WORLD)]
    dist.all_gather(parts, loc)
    return F.normalize(torch.cat(parts)[:K], dim=1)


def assign_pass(x, cent16, chunk, sums):
    K = cent16.shape[0]
    counts = torch.zeros(K, dtype=torch.float32, device=DEV)
    obj = torch.zeros((), dtype=torch.float64, device=DEV)
    ones = torch.ones(chunk, dtype=torch.float32, device=DEV)
    for xc in x.chunks(chunk):
        v, lab = (xc @ cent16.t()).max(1)
        counts.index_add_(0, lab, ones[:len(lab)])
        obj += (1.0 - v.float()).sum(dtype=torch.float64)
        sums.index_add_(0, lab, xc.float())
    dist.all_reduce(counts)
    dist.all_reduce(obj)
    dist.all_reduce(sums)
    return float(obj), counts


def lloyd(x, init, iters, chunk, seed):
    K = init.shape[0]
    n_total = len(x) * WORLD
    cent = init.half()
    g = torch.Generator(device=DEV).manual_seed(seed + 17)
    for it in range(iters):
        t0 = time.time()
        sums = torch.zeros(K, D, dtype=torch.float32, device=DEV)
        obj, counts = assign_pass(x, cent, chunk, sums)
        empty = counts == 0
        n_empty = int(empty.sum())
        new = sums / counts.clamp_min(1)[:, None]
        if n_empty:                                   # reseed on random rows (rank 0's)
            rows = x.gather(torch.randint(0, len(x), (n_empty,), device=DEV, generator=g)).float()
            dist.broadcast(rows, src=0)
            new[empty] = rows
        cent = F.normalize(new, dim=1).half()
        log(f"iter {it + 1}/{iters}: mean 1 - cos {obj / n_total:.6f}, {n_empty} empty  [{time.time() - t0:.0f}s]")
    return F.normalize(cent.float(), dim=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, help="s2naip.curate work dir after its merge step")
    ap.add_argument("--k", type=int, default=0, help="clusters (0: pool tiles / 200)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--chunk", type=int, default=32768)
    ap.add_argument("--threads", type=int, default=8, help="parquet readers per rank")
    ap.add_argument("--gpu-rows", type=int, default=0, help="rows per rank kept on the GPU (0: what fits)")
    ap.add_argument("--reserve-gb", type=float, default=18, help="GPU memory left for work when --gpu-rows is 0")
    args = ap.parse_args()
    init_dist()
    W = Path(args.work)
    x, meta = load_rows(W, args.gpu_rows, args.reserve_gb, args.threads)
    K = args.k or int(round(meta["tiles"] / 200))
    log(f"K = {K:,}")
    init = initial_centroids(x, K, args.seed)
    t0 = time.time()
    c = lloyd(x, init, args.iters, args.chunk, args.seed)
    if RANK == 0:
        np.save(W / "centroids.npy", c.cpu().numpy().astype(np.float32))
        (W / "kmeans.json").write_text(json.dumps({"N": meta["N"], "rows_used": len(x) * WORLD, "world": WORLD,
                                                   "K": K, "seed": args.seed, "sec": round(time.time() - t0)}))
    log(f"centroids -> {W / 'centroids.npy'}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
