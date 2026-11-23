"""Apply a Sentinel-2 keep-list to Sentinel-1 at a fixed budget (paper Table 4, "curated from Sentinel-2").

    python -m geoselect.transfer --keeplist S2_LIST.parquet --s1_images CORE_S1RTC/images \
        --s1_metadata CORE_S1RTC/metadata.parquet --fraction 0.1 --out S1_LIST.parquet

S1 and S2 products of a grid cell are different acquisitions, so the S2 selection is carried over by
grid cell: every S1 training observation of a selected cell is a candidate. The candidates are then
drawn uniformly (seed 1234) down to `fraction` of the S1 training split, so that the subset has the
same size as one curated from S1 embeddings. Writes S1 (grid_cell, timestamp) keys; train with
dataset.keep_match=row.

--s1_metadata (the metadata.parquet of the Core-S1RTC release) gives the keys without opening the
image shards; the timestamp is the 5th field of the S1 product id.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SPLIT_FILE = Path(__file__).resolve().parents[1] / "src" / "data" / "splits" / "majortom_s1.json"


def train_keys(images, metadata, split_file):
    """(grid_cell, timestamp) of every row of the S1 training split, in shard order."""
    split = json.loads(Path(split_file).read_text())
    held_out = set(split["val"]) | set(split["test"])
    shards = [p for p in sorted(Path(images).glob("*.parquet")) if p.name not in held_out]
    by_shard = {}
    if metadata:
        df = pq.read_table(metadata, columns=["grid_cell", "product_id", "parquet_url", "parquet_row"]).to_pandas()
        df["shard"] = df["parquet_url"].str.rsplit("/", n=1).str[-1]
        df["timestamp"] = df["product_id"].str.split("_").str[4]
        df = df.drop_duplicates(["shard", "parquet_row"]).sort_values(["shard", "parquet_row"])
        by_shard = {s: g[["grid_cell", "timestamp"]] for s, g in df.groupby("shard", sort=False)}

    def read(p):
        return (pq.read_table(p, columns=["grid_cell", "product_datetime"]).to_pandas()
                .rename(columns={"product_datetime": "timestamp"}))
    keys = pd.concat([by_shard[p.name] if p.name in by_shard else read(p) for p in shards], ignore_index=True)
    return np.asarray(keys["grid_cell"], dtype=str), np.asarray(keys["timestamp"], dtype=str)


def sample_keys(cells, stamps, selected_cells, budget, seed):
    """Uniform draw of candidate keys worth `budget` training rows (a duplicated row counts twice)."""
    key = np.char.add(np.char.add(cells, "|"), stamps)
    _, key_of_row, counts = np.unique(key, return_inverse=True, return_counts=True)
    rep = np.empty(len(counts), dtype=np.int64)
    rep[key_of_row[::-1]] = np.arange(len(key) - 1, -1, -1)            # first row of each key
    pool = np.unique(key_of_row[np.isin(cells, list(selected_cells))])
    if counts[pool].sum() < budget:
        raise SystemExit(f"the keep-list covers {counts[pool].sum():,} S1 training rows, fewer than {budget:,}")
    rng = np.random.default_rng(seed)
    if counts[pool].max() == 1:
        chosen = rng.choice(pool, size=budget, replace=False)
    else:
        chosen, taken = [], 0
        for j in rng.permutation(pool.size):
            if counts[pool[j]] <= budget - taken:
                chosen.append(pool[j])
                taken += counts[pool[j]]
                if taken == budget:
                    break
    return rep[np.sort(np.asarray(chosen))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keeplist", required=True, help="Sentinel-2 keep-list (grid_cell column)")
    p.add_argument("--s1_images", required=True, help="Core-S1RTC image shards")
    p.add_argument("--s1_metadata", help="Core-S1RTC metadata.parquet (fast key index)")
    p.add_argument("--split_file", default=str(SPLIT_FILE), help="validation and test shards of Core-S1RTC")
    p.add_argument("--fraction", type=float, required=True, help="budget, as a fraction of the S1 training split")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    cells, stamps = train_keys(args.s1_images, args.s1_metadata, args.split_file)
    selected = set(pq.read_table(args.keeplist, columns=["grid_cell"]).column("grid_cell").to_pylist())
    budget = int(round(args.fraction * len(cells)))
    rows = sample_keys(cells, stamps, selected, budget, args.seed)
    pq.write_table(pa.table({"grid_cell": cells[rows], "timestamp": stamps[rows]}), args.out)
    print(f"{len(rows):,} S1 keys = {budget:,} of {len(cells):,} training rows -> {args.out}")


if __name__ == "__main__":
    main()
