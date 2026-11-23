"""Hierarchical k-means curation (Vo et al., 2024), optionally after pHash deduplication.

    python -m baselines.hierarchical_kmeans --embeddings EMB --out OUT --fractions 0.01
    python -m baselines.hierarchical_kmeans --embeddings EMB --out OUT --images MAJOR_TOM_SHARDS

EMB is an embedding release (see ``python -m baselines.semdedup``); its rows are
mean-pooled per tile into OUT/cache. A hierarchy of k-means is built bottom-up
(each level clusters the centroids of the level below, K = N/200 leaves and
--branching times fewer clusters per level). The budget is split top-down as
equally as possible between the children of every node, capped by subtree size,
and tiles are drawn at random within each leaf: dense concepts are down-sampled,
rare ones kept whole.

With --images, perceptual duplicates are removed first: each band's DCT
perceptual hash is concatenated per tile, and tiles within --phash_max_hamming
bits of each other keep their first occurrence. Budgets are fractions of the
tiles in the cache.

The within-leaf draws come from ONE generator seeded with --seed and consumed
in the order of --fractions, so a list depends on the fractions before it.
k-means runs with deterministic GPU kernels: the leaf budgets, and with them the
draws, are sensitive to any change of the clustering.
"""
import argparse
import io
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from geoselect import keeplists
from geoselect.embeddings import ensure_cache, list_parquets, open_field
from geoselect.semdedup import compute_dtype, kmeans
from .metadata import TIMESTAMP_COLUMNS, allocate

BAND = re.compile(r"^B(\d+)([A-Za-z]?)$")
HASH_SIZE = 8       # 8x8 low-frequency DCT block -> 64 bits per band
DCT_RES = 32        # bands are resized to 32x32 before the DCT
PAIR_CAP = 2048     # larger hash buckets use a bounded greedy pass


# --- perceptual hash --------------------------------------------------------
def _band_bits(img):
    from PIL import Image
    from scipy.fft import dctn
    a = np.asarray(img, dtype=np.float32)
    a = a if a.ndim == 2 else np.squeeze(a)
    if a.shape != (DCT_RES, DCT_RES):
        a = np.asarray(Image.fromarray(a, mode="F").resize((DCT_RES, DCT_RES), Image.BILINEAR), dtype=np.float32)
    low = dctn(a, norm="ortho")[:HASH_SIZE, :HASH_SIZE]
    return (low > np.median(low)).reshape(-1)


def _hash_shard(args):
    """(keys DataFrame, fingerprints (n, bytes) uint8, valid (n,)) for one image shard."""
    from PIL import Image
    path, bands = args
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)
    ts = next(c for c in TIMESTAMP_COLUMNS if c in names)
    has_pid = "product_id" in names
    per_band = (HASH_SIZE * HASH_SIZE + 7) // 8
    keys, fps, valids = [], [], []
    for rg in range(pf.num_row_groups):          # one row group at a time bounds memory
        t = pf.read_row_group(rg, columns=bands + ["grid_cell", ts] + (["product_id"] if has_pid else []))
        keys.append(pd.DataFrame({"grid_cell": t["grid_cell"].to_pylist(), "timestamp": t[ts].to_pylist(),
                                  "product_id": t["product_id"].to_pylist() if has_pid else None}))
        fp = np.zeros((t.num_rows, len(bands) * per_band), np.uint8)
        valid = np.ones(t.num_rows, bool)
        cols = [t[b].to_pylist() for b in bands]
        for i in range(t.num_rows):
            try:
                for j, col in enumerate(cols):
                    fp[i, j * per_band:(j + 1) * per_band] = np.packbits(_band_bits(np.array(Image.open(io.BytesIO(col[i])))))
            except Exception:
                fp[i], valid[i] = 0, False
        fps.append(fp)
        valids.append(valid)
    return pd.concat(keys, ignore_index=True), np.concatenate(fps), np.concatenate(valids)


def image_hashes(images, cache_path, workers):
    """Fingerprints of every image row, cached as parquet (keys + phash + phash_valid)."""
    if os.path.exists(cache_path):
        return pd.read_parquet(cache_path)
    shards = [s for s in list_parquets(images) if "grid_cell" in (names := pq.ParquetFile(s).schema_arrow.names)
              and any(BAND.match(n) for n in names)]
    if not shards:
        raise SystemExit(f"no image shards (B* band columns) under {images}")
    names = pq.ParquetFile(shards[0]).schema_arrow.names
    bands = sorted((n for n in names if BAND.match(n)), key=lambda n: (int(BAND.match(n)[1]), BAND.match(n)[2]))
    print(f"hashing bands {bands} of {len(shards)} shards")
    with ProcessPoolExecutor(workers) as ex:
        parts = list(ex.map(_hash_shard, [(s, bands) for s in shards]))
    df = pd.concat([k.assign(phash=list(fp), phash_valid=v) for k, fp, v in parts], ignore_index=True)
    df.to_parquet(cache_path + ".tmp", index=False)
    os.replace(cache_path + ".tmp", cache_path)
    return df


def _components(H, max_hamming):
    """Connected components of fingerprints within ``max_hamming`` bits (exact for any threshold)."""
    uniq, inv = np.unique(H, axis=0, return_inverse=True)
    inv = inv.reshape(-1)
    U = uniq.shape[0]
    if max_hamming <= 0 or U <= 1:
        return inv
    parent = np.arange(U)

    def find(x):
        r = x
        while parent[r] != r:
            r = parent[r]
        while parent[x] != r:
            parent[x], x = r, parent[x]
        return r

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def dist(a, b):
        return np.bitwise_count(a ^ b).sum(axis=-1)

    # pigeonhole: two codes within T bits agree exactly on at least one of T + 1 bit-bands
    bits = np.unpackbits(uniq, axis=1)
    edges = np.linspace(0, bits.shape[1], max_hamming + 2, dtype=np.int64)
    for bi in range(max_hamming + 1):
        _, bucket = np.unique(np.packbits(bits[:, edges[bi]:edges[bi + 1]], axis=1), axis=0, return_inverse=True)
        bucket = bucket.reshape(-1)
        order = np.argsort(bucket, kind="stable")
        change = np.flatnonzero(np.diff(bucket[order])) + 1
        starts, ends = np.concatenate(([0], change)), np.concatenate((change, [len(order)]))
        for g in np.flatnonzero(ends - starts > 1):
            members = order[starts[g]:ends[g]]
            if members.size <= PAIR_CAP:
                sub = uniq[members]
                for a in range(members.size - 1):
                    for h in np.flatnonzero(dist(sub[a][None, :], sub[a + 1:]) <= max_hamming):
                        union(int(members[a]), int(members[a + 1 + h]))
            else:
                reps = []
                for m in members:
                    if reps:
                        d = dist(uniq[m][None, :], uniq[reps])
                        j = int(np.argmin(d))
                        if d[j] <= max_hamming:
                            union(int(m), reps[j])
                            continue
                    reps.append(int(m))
    _, comp = np.unique(np.array([find(i) for i in range(U)]), return_inverse=True)
    return comp.reshape(-1)[inv]


def _tile_key(df):
    """grid_cell + sensing time reduced to its digits, so releases that format it differently still join."""
    return (df["grid_cell"].astype(str) + "|"
            + df["timestamp"].astype(str).str.replace(r"\D", "", regex=True).str[:14])


def phash_survivors(meta, hashes, max_hamming):
    """Indices of the tiles kept after collapsing perceptual duplicates to their first occurrence."""
    hashes = hashes.assign(_key=_tile_key(hashes)).drop_duplicates("_key")
    m = pd.DataFrame({"_key": _tile_key(meta), "_row": np.arange(len(meta))}).merge(
        hashes[["_key", "phash", "phash_valid"]], on="_key", how="left").sort_values("_row")
    valid = m["phash_valid"].fillna(False).to_numpy(bool) & m["phash"].notna().to_numpy()
    keep = np.ones(len(meta), bool)
    pos = np.flatnonzero(valid)
    if pos.size:
        labels = _components(np.stack([np.asarray(h, np.uint8) for h in m["phash"].to_numpy()[pos]]), max_hamming)
        first = np.zeros(pos.size, bool)
        first[np.unique(labels, return_index=True)[1]] = True
        keep[pos] = first
    print(f"pHash: {len(meta) - keep.sum():,} of {len(meta):,} tiles are perceptual duplicates")
    return np.flatnonzero(keep)


# --- hierarchical k-means ---------------------------------------------------
def hierarchy(X, levels, branching, seed, device, iters=20, sample_size=4_000_000, batch=100_000):
    """Leaf assignment of every row of X, parents per level, and subtree sizes."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    N = X.shape[0]
    ks = [min(min(50_000, max(1, N // 200)), N)]
    for _ in range(levels - 1):
        ks.append(max(1, ks[-1] // branching))
        if ks[-1] == 1:
            break

    sample = np.sort(np.random.choice(N, min(N, sample_size), replace=False))
    dtype = compute_dtype(device)
    x = F.normalize(torch.from_numpy(np.ascontiguousarray(X[sample])).to(device).float(), p=2, dim=1).to(dtype)
    centroids = []
    for k in ks:
        x = kmeans(x, k, iters, batch, generator)
        centroids.append(x)
    parents = [(centroids[l] @ centroids[l + 1].t()).argmax(dim=1).cpu().numpy().astype(np.int64)
               for l in range(len(centroids) - 1)]

    leaf = np.empty(N, dtype=np.int64)
    for s in range(0, N, batch):
        xb = F.normalize(torch.from_numpy(np.ascontiguousarray(X[s:s + batch])).to(device).float(), p=2, dim=1).to(dtype)
        leaf[s:s + batch] = (xb @ centroids[0].t()).max(dim=1).indices.cpu().numpy()
    sizes = [np.bincount(leaf, minlength=centroids[0].shape[0]).astype(np.int64)]
    for l, par in enumerate(parents):
        up = np.zeros(centroids[l + 1].shape[0], dtype=np.int64)
        np.add.at(up, par, sizes[l])
        sizes.append(up)
    return leaf, parents, sizes


def leaf_budget(n_keep, parents, sizes):
    """Top-down balanced split of ``n_keep`` tiles down to the leaves."""
    budget = allocate(n_keep, sizes[-1])
    for l in range(len(parents) - 1, -1, -1):
        child = np.zeros(len(parents[l]), dtype=np.int64)
        order = np.argsort(parents[l], kind="stable")
        starts = np.searchsorted(parents[l][order], np.arange(len(budget)))
        ends = np.searchsorted(parents[l][order], np.arange(len(budget)), side="right")
        for p in range(len(budget)):
            if budget[p] > 0 and ends[p] > starts[p]:
                kids = order[starts[p]:ends[p]]
                child[kids] = allocate(int(budget[p]), sizes[l][kids])
        budget = child
    return budget


def select(leaf, budget, rng):
    """Draw budget[leaf] random members of every leaf; returns sorted row indices."""
    order = np.argsort(leaf, kind="stable")
    starts = np.searchsorted(leaf[order], np.arange(len(budget)))
    ends = np.searchsorted(leaf[order], np.arange(len(budget)), side="right")
    keep = np.zeros(leaf.size, bool)
    for k in range(len(budget)):
        members = order[starts[k]:ends[k]]
        if budget[k] > 0:
            keep[members if budget[k] >= members.size else rng.choice(members, int(budget[k]), replace=False)] = True
    return np.flatnonzero(keep)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings", required=True, help="embedding parquet shards")
    p.add_argument("--out", required=True)
    p.add_argument("--fractions", default="0.01", help="comma-separated budgets, as fractions of the tiles")
    p.add_argument("--images", help="Major-TOM image shards: remove perceptual duplicates first")
    p.add_argument("--phash_max_hamming", type=int, default=0, help="0 = only exact perceptual duplicates")
    p.add_argument("--levels", type=int, default=3)
    p.add_argument("--branching", type=int, default=10, help="cluster-count ratio between levels")
    p.add_argument("--workers", type=int, default=8, help="processes for hashing")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    # Deterministic GPU reductions: k-means centroid sums otherwise depend on the order of atomic adds.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)

    cache = os.path.join(args.out, "cache")
    meta, field_path = ensure_cache(args.embeddings, cache, args.device)
    n_archive = len(meta)
    rows = np.arange(n_archive)
    if args.images:
        hashes = image_hashes(args.images, os.path.join(cache, "phash.parquet"), args.workers)
        rows = phash_survivors(meta, hashes, args.phash_max_hamming)
    X = open_field(field_path, n_archive)
    leaf, parents, sizes = hierarchy(X[rows] if args.images else X, args.levels, args.branching,
                                     args.seed, args.device)

    rng = np.random.default_rng(args.seed)
    selections = []
    for f in (float(f) for f in args.fractions.split(",") if f.strip()):
        kept = rows[select(leaf, leaf_budget(min(rows.size, int(round(f * n_archive))), parents, sizes), rng)]
        selections.append((f, kept))
    method = "phash_hierarchical_kmeans" if args.images else "hierarchical_kmeans"
    keeplists.write(args.out, method, meta, selections, n_archive,
                    {"levels": [len(s) for s in sizes], "n_pool": int(rows.size)})


if __name__ == "__main__":
    main()
