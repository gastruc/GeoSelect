"""GeoSelect: select a fixed-budget subset of an EO archive.

    python -m geoselect --embeddings EMB --local_diversity L.parquet --out OUT --fractions 0.01

  EMB     global embeddings f_i, one row per observation: parquet shards with
          `embedding`, `grid_cell`, `timestamp` (and `product_id`), e.g. the
          Major-TOM/Core-S2L2A-UniverSat release. Cached once in OUT/cache.
  L       the candidate pool and its local diversity: parquet with `grid_cell`,
          `timestamp`, `local_diversity` (python -m geoselect.local_diversity).
          The paper's pools are released in keeplists/.

Writes OUT/<variant>_<budget>.parquet, a keep-list of (grid_cell, timestamp) rows.
Budgets are fractions of the archive (the rows of EMB unless --archive_size is given);
the selection is made inside the pool. Variants (Table 5 of the paper):

  geoselect      SemDeDup cluster budgets, top joint score S_i in each cluster
  local_ranking  SemDeDup cluster budgets, top L_i in each cluster
  local_filter   SemDeDup on the locally most diverse half of the pool
  local_only     top L_i over the whole pool

With the same inputs, seed and GPU type, the paper's keep-lists are reproduced exactly.
"""
import argparse
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

from .embeddings import ensure_cache, list_parquets, open_field
from .select import VARIANTS, Selector


def budget_tag(frac):
    return f"{100 * frac:g}pct"


def load_pool(local_diversity, meta, field_path, device):
    """Pool rows that have an embedding, in the order of the local-diversity file."""
    pool = pq.read_table(local_diversity, columns=["grid_cell", "timestamp", "local_diversity"]).to_pandas()
    meta = meta[["grid_cell", "timestamp"]].assign(row=np.arange(len(meta)))
    merged = pool.merge(meta, on=["grid_cell", "timestamp"], how="inner")
    print(f"pool: {len(pool):,} tiles, {len(merged):,} with an embedding", flush=True)
    field = open_field(field_path, len(meta))
    rows = merged["row"].to_numpy()
    emb = torch.empty(len(rows), field.shape[1], dtype=torch.float32, device=device)
    order = np.argsort(rows)
    for s in range(0, len(rows), 200_000):
        sl = order[s:s + 200_000]
        emb[torch.as_tensor(sl, device=device)] = torch.from_numpy(
            np.ascontiguousarray(field[rows[sl]])).to(device).float()
    return merged, F.normalize(emb, dim=1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--embeddings", required=True, help="embedding parquet shards (file, directory or glob)")
    p.add_argument("--local_diversity", required=True, help="pool parquet with grid_cell, timestamp, local_diversity")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--fractions", default="0.01", help="comma-separated budgets, as fractions of the archive")
    p.add_argument("--archive_size", type=int, help="archive size the fractions refer to (default: rows of --embeddings)")
    p.add_argument("--variants", default="geoselect", help=f"comma-separated, among {', '.join(VARIANTS)}")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kmeans_iters", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    variants = [v for v in args.variants.split(",") if v]
    unknown = set(variants) - set(VARIANTS)
    if unknown:
        p.error(f"unknown variants {sorted(unknown)}")
    n_archive = args.archive_size or sum(pq.ParquetFile(f).metadata.num_rows for f in list_parquets(args.embeddings))
    fractions = [float(f) for f in args.fractions.split(",") if f.strip()]

    meta, field_path = ensure_cache(args.embeddings, os.path.join(args.out, "cache"), args.device)
    pool, emb = load_pool(args.local_diversity, meta, field_path, args.device)
    selector = Selector(emb, pool["local_diversity"].to_numpy(), args.seed, args.kmeans_iters)

    for variant in variants:
        for frac in fractions:
            budget = round(frac * n_archive)
            sel = selector.select(budget, variant)
            path = os.path.join(args.out, f"{variant}_{budget_tag(frac)}.parquet")
            pq.write_table(pa.table({"grid_cell": pool["grid_cell"].to_numpy()[sel],
                                     "timestamp": pool["timestamp"].to_numpy()[sel]}), path)
            print(f"{variant} {frac:g} of {n_archive:,} -> {len(sel):,} tiles: {path}", flush=True)


if __name__ == "__main__":
    main()
