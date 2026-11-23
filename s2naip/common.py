"""Layout and helpers shared by the S2-NAIP steps.

Images are keyed by the AI2-S2-NAIP identifiers (projection, col, row, index): the UTM EPSG code,
the 640 m tile column and row, and the position of the image in the tile's Sentinel-2 stack
(``index`` of sentinel2.csv). A tar holds the tiles (col // 32, row // 32) of one projection.
"""
from __future__ import annotations

import glob
import os
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

KEYS = ["projection", "col", "row", "index"]
TAR_SIDE = 32
S2NAIP_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]

# GPU-ready record of one image (written by s2naip.clean): raw little-endian uint16,
# [B02, B03, B04, B08 @ 64x64 | B05, B06, B07, B8A, B11, B12 @ 32x32], radiometric offset removed.
HI_LEN, LO_LEN = 4 * 64 * 64, 6 * 32 * 32
REC_LEN = HI_LEN + LO_LEN                      # 22,528 uint16 = 45,056 bytes
HI_SLOTS = [0, 1, 2, 6]                        # record B02 B03 B04 B08 -> S2NAIP_BANDS
LO_SLOTS = [3, 4, 5, 7, 8, 9]                  # record B05 B06 B07 B8A B11 B12 -> S2NAIP_BANDS
ROW_BITS = 16                                  # training index: tar_id << 16 | ready_row


def log(*a):
    print(time.strftime("[%m-%d %H:%M:%S]"), *a, flush=True)


def tile_hash(proj, col, row) -> np.ndarray:
    """splitmix64 of the tile key; stable across runs and machines."""
    k = ((proj.astype(np.uint64) << np.uint64(42))
         ^ ((col.astype(np.int64) & 0x1FFFFF).astype(np.uint64) << np.uint64(21))
         ^ (row.astype(np.int64) & 0x1FFFFF).astype(np.uint64))
    with np.errstate(over="ignore"):
        z = k + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return z ^ (z >> np.uint64(31))


def is_val_tile(proj, col, row, val_mod: int) -> np.ndarray:
    """Validation tiles: every date of 1 / val_mod of the tiles is held out."""
    return (tile_hash(proj, col, row) % np.uint64(val_mod)) == 0


def list_tars(root) -> list[tuple[str, str]]:
    """(zone dir, stem) of every source tar, sorted: the order of the embedding pool."""
    root = Path(root)
    out = []
    for d in sorted(root.glob("sentinel2_*")):
        if d.is_dir():
            out += [(d.name, p.stem) for p in sorted(d.glob("*.tar"))]
    if not out:                                # roots that only hold quality/ (+ ready/)
        for d in sorted((root / "quality").glob("sentinel2_*")):
            out += [(d.name, p.stem) for p in sorted(d.glob("*.parquet"))]
    return out


def quality_files(root) -> list[str]:
    return sorted(glob.glob(os.path.join(str(root), "quality", "sentinel2_*", "*.parquet")))


def kept_mask(q: pa.Table, max_cloud: float, max_nodata: float) -> np.ndarray:
    """Images of a quality table that enter the pool: one per datatake, decoded, clear, complete."""
    rr = q["ready_row"].to_numpy()
    cf = np.nan_to_num(q["cloud_frac"].to_numpy(zero_copy_only=False), nan=np.inf)
    nd = np.nan_to_num(q["nodata_frac"].to_numpy(zero_copy_only=False), nan=np.inf)
    return (rr >= 0) & (cf <= max_cloud) & (nd <= max_nodata)


def save(path, arr):
    """np.save, atomically."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def read_fsl(t: pa.Table, col: str) -> np.ndarray:
    """A fixed-size-list float16 column as an (n, d) array."""
    a = t[col].combine_chunks()
    return np.asarray(a.values.to_numpy(zero_copy_only=False), dtype=np.float16).reshape(len(t), -1)


def write_keep_list(path, proj, col, row, idx):
    """Keep-list parquet: the four key columns, sorted, zstd."""
    proj, col, row, idx = (np.asarray(x) for x in (proj, col, row, idx))
    o = np.lexsort((idx, row, col, proj))
    tbl = pa.table({"projection": pa.array(proj[o].astype(np.int32)), "col": pa.array(col[o].astype(np.int32)),
                    "row": pa.array(row[o].astype(np.int32)), "index": pa.array(idx[o].astype(np.int16))})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(tbl, path, compression="zstd", compression_level=19)
    return len(tbl)
