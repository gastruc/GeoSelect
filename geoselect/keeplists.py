"""Writing keep-lists, the common output of GeoSelect and every baseline.

A keep-list is a parquet of (grid_cell, timestamp, product_id) rows, named
``<method>_<fraction>.parquet`` where the fraction is of the whole archive.
Train on one with ``dataset.keep_rows_path=<keep-list>``.
"""
import json
import os

import pyarrow as pa
import pyarrow.parquet as pq

from .embeddings import META_COLUMNS


def tag(frac):
    return f"{frac:.4f}".rstrip("0").rstrip(".")


def write(out_dir, method, keys, selections, n_archive, extra=None):
    """Write one keep-list per (requested fraction, kept row indices).

    ``keys`` holds the META_COLUMNS of every tile. A list that cannot hold its
    budget (e.g. Europe is only 7% of the archive) is named after the fraction it
    actually holds. Returns the written paths; a ``<method>.json`` summary
    accumulates across runs.
    """
    os.makedirs(out_dir, exist_ok=True)
    if not isinstance(keys, pa.Table):
        keys = pa.Table.from_pandas(keys[META_COLUMNS], preserve_index=False)
    summary_path = os.path.join(out_dir, f"{method}.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {"keep_lists": {}}
    summary.update({"method": method, "n_archive": n_archive, **(extra or {})})

    paths = []
    for frac, rows in selections:
        actual = len(rows) / n_archive
        t = tag(frac) if abs(actual - frac) <= max(0.02 * frac, 1e-6) else tag(actual)
        if t != tag(frac):
            print(f"  {method}: budget {frac:g} not reachable, kept {actual:.4%} of the archive")
        path = os.path.join(out_dir, f"{method}_{t}.parquet")
        pq.write_table(keys.take(rows), path)
        summary["keep_lists"][t] = {"path": path, "tiles": int(len(rows)), "fraction": actual}
        print(f"  {frac:g} of the archive -> {path}  ({len(rows):,} tiles)")
        paths.append(path)
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    return paths
