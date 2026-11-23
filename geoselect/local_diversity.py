"""Candidate pool and local diversity L_i (paper Eqs. 2-3).

    python -m geoselect.local_diversity --stats STATS_DIR --out L.parquet

STATS_DIR holds the shards of python -m geoselect.extract. The pool keeps the first occurrence of
each (grid_cell, timestamp) with at most --nodata_max missing pixels and, for Sentinel-2, at most
--cloud_max cloud (thick + thin + shadow). Then

    L_i = 1/2 sum_d log(1 + sigma_{i,d}^2 / eps_d^2),   eps_d = median of sigma_{j,d} over the pool.

Writes the pool, in shard order, as (grid_cell, timestamp, local_diversity): the input of
python -m geoselect. The paper's pools are released in keeplists/.
"""
import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .embeddings import list_parquets
from .extract import read_stats

COLUMNS = ["grid_cell", "timestamp", "emb_std", "nodata_frac", "cloud_thick", "cloud_thin", "cloud_shadow"]


def coding_rate(sigma, eps, chunk=200_000):
    """Diagonal coding rate of each row of sigma (N x D) in float32."""
    out = np.empty(len(sigma), dtype=np.float32)
    for s in range(0, len(sigma), chunk):
        x = sigma[s:s + chunk].astype(np.float32)
        out[s:s + chunk] = 0.5 * np.log1p((x / eps[None]) ** 2).sum(1)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stats", required=True, help="statistics shards of python -m geoselect.extract")
    p.add_argument("--out", required=True)
    p.add_argument("--nodata_max", type=float, default=0.01)
    p.add_argument("--cloud_max", type=float, default=0.05, help="ignored when the shards have no cloud shares")
    args = p.parse_args()

    parts = [read_stats(f, COLUMNS) for f in list_parquets(args.stats) if pq.ParquetFile(f).metadata.num_rows]
    d = {k: np.concatenate([x[k] for x in parts]) for k in COLUMNS}
    cells, stamps = d["grid_cell"].astype(str), d["timestamp"].astype(str)
    _, first = np.unique(np.char.add(np.char.add(cells, "|"), stamps), return_index=True)
    valid = np.zeros(len(cells), dtype=bool)
    valid[first] = True
    valid &= d["nodata_frac"] <= args.nodata_max
    cloud = d["cloud_thick"] + d["cloud_thin"] + d["cloud_shadow"]
    if np.isfinite(cloud).any():
        valid &= cloud <= args.cloud_max
    print(f"{len(cells):,} observations, pool {valid.sum():,}")

    eps = np.median(d["emb_std"][valid].astype(np.float32), axis=0)
    L = coding_rate(d["emb_std"][valid], eps)
    pq.write_table(pa.table({"grid_cell": cells[valid], "timestamp": stamps[valid], "local_diversity": L}),
                   args.out, compression="zstd")
    q = np.quantile(L, [0.1, 0.5, 0.9])
    print(f"L_i p10 {q[0]:.1f}, p50 {q[1]:.1f}, p90 {q[2]:.1f} -> {args.out}")


if __name__ == "__main__":
    main()
