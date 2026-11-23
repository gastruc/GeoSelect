"""Per-band mean/std of Major-TOM Core-S2L2A or Core-S1RTC shards, for training and embedding.

    python src/compute_norm.py --sensor s2 --root CORE_S2L2A_SHARDS --out NORM_DIR/NORM_s2l2a.json
    python src/compute_norm.py --sensor s1 --root CORE_S1RTC_SHARDS --out NORM_DIR/NORM_s1.json --max_tiles 20000

The statistics pool every pixel of every tile (Chan's parallel update), in the
exact form the data loader emits: for S1, vv and vh in dB plus their ratio
channel, with the units recorded so a mismatched file is refused at load time.
The statistics of every run of the paper ship in src/data/norms/majortom/; this
script is for other collections. The dataset computes the file itself when
missing, but in a single slow pass; precomputing it with many workers is faster.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import rasterio
import torch
from PIL import Image
from tqdm import tqdm
from multiprocessing import Pool

# The S1 unit conversion and ratio channel come from the data loader itself.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.MajorTOM import (  # noqa: E402
    OUTPUT_UNITS_DEFAULT,
    S1_UNITS,
    MajorTOMS1Dataset,
    s1_convert_units,
    s1_ratio_channel,
)


ALL_BANDS: List[str] = [
    "B01", "B02", "B03", "B04", "B05", "B06",
    "B07", "B08", "B8A", "B09", "B11", "B12",
]

S1_BANDS: List[str] = list(MajorTOMS1Dataset.DEFAULT_BANDS)          # ["vv", "vh"]
S1_EXTRA_CHANNELS: List[str] = list(MajorTOMS1Dataset.EXTRA_CHANNELS)  # ["vv_vh_ratio"]

# Raw band columns to decode, and channels derived from them.
SENSORS: Dict[str, Dict] = {
    "s2": {"bands": ALL_BANDS, "extra": []},
    "s1": {"bands": S1_BANDS,  "extra": S1_EXTRA_CHANNELS},
}


def _decode_tiff(raw: bytes) -> np.ndarray:
    """GeoTIFF bytes -> 2-D array (uint16 S2 path, via PIL)."""
    with io.BytesIO(raw) as buf:
        return np.array(Image.open(buf))


def _decode_raster(raw: bytes) -> np.ndarray:
    """GeoTIFF bytes -> 2-D array via rasterio (S1 bands are float32 linear power)."""
    with rasterio.io.MemoryFile(raw) as mf:
        with mf.open() as ds:
            return ds.read(1)


def _derived_arrays(
    sensor: str, band_arrays: List[np.ndarray], units: str
) -> List[np.ndarray]:
    """Derived channels (the S1 vv/vh ratio), from bands already in ``units``."""
    if sensor != "s1":
        return []
    bands = SENSORS["s1"]["bands"]
    vv = band_arrays[bands.index("vv")].astype(np.float64)
    vh = band_arrays[bands.index("vh")].astype(np.float64)
    return [s1_ratio_channel(vv, vh, units)]


def build_full_index(shards: List[Path]) -> List[Tuple[Path, int]]:
    full_index: List[Tuple[Path, int]] = []
    for shard in shards:
        n = pq.ParquetFile(shard).metadata.num_rows
        full_index.extend([(shard, i) for i in range(n)])
    return full_index


def read_row(pf: pq.ParquetFile, row_idx: int, columns: List[str]):
    """One row as a 1-row table, read from its row group."""
    starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
    g = int(np.searchsorted(starts, row_idx, side="right")) - 1
    return pf.read_row_group(g, columns=columns).slice(row_idx - int(starts[g]), 1)


def _tile_stats(args):
    """(mean[C], var[C]) of one tile over its raw bands and derived channels; None if unreadable."""
    path_str, row_idx, bands, sensor, units = args
    path = Path(path_str)
    decode = _decode_tiff if sensor == "s2" else _decode_raster
    try:
        pf = pq.ParquetFile(path)
        row = read_row(pf, row_idx, columns=bands)

        arrays = []
        for b in bands:
            if b not in row.column_names:
                raise KeyError(f"Missing band '{b}' in shard {path}")
            arrays.append(decode(row[b][0].as_py()))
        if sensor == "s1":
            arrays = s1_convert_units(arrays, MajorTOMS1Dataset.SOURCE_UNITS, units)
        arrays = [a.astype(np.float64) for a in arrays + _derived_arrays(sensor, arrays, units)]

        # nodata may be NaN; skip it without touching tiles that have none
        means = [float(a.mean()) if np.isfinite(a).all() else float(np.nanmean(a)) for a in arrays]
        v2s = [float(a.var()) if np.isfinite(a).all() else float(np.nanvar(a)) for a in arrays]
        return np.array(means, dtype=np.float64), np.array(v2s, dtype=np.float64)
    except Exception as e:
        print(f"Warning: skipping tile {path} (row {row_idx}) due to error: {e}", flush=True)
        return None


def compute_mean_std(
    root: Path,
    glob_pattern: str,
    bands: List[str],
    num_workers: int = 1,
    sensor: str = "s2",
    max_tiles: int = 0,
    units: str = OUTPUT_UNITS_DEFAULT,
) -> Dict[str, List[float]]:
    shards = sorted(root.glob(glob_pattern))
    if not shards:
        raise FileNotFoundError(f"No '{glob_pattern}' files found in: {root}")

    full_index = build_full_index(shards)

    # evenly spaced over the whole archive: shards are regional
    if max_tiles and 0 < max_tiles < len(full_index):
        picks = np.linspace(0, len(full_index) - 1, max_tiles, dtype=np.int64)
        full_index = [full_index[int(i)] for i in picks]
        print(f"Subsampling {len(full_index):,} evenly-spaced tiles for the stats.")

    channel_names = list(bands) + list(SENSORS[sensor]["extra"])

    means = torch.zeros(len(channel_names), dtype=torch.float64)
    m2 = torch.zeros(len(channel_names), dtype=torch.float64)
    count = 0  # tiles accumulated (every tile has the same pixel count)

    tasks = [(str(p), idx, bands, sensor, units) for p, idx in full_index]

    if num_workers <= 1:
        iterable = map(_tile_stats, tasks)
        pool = None
    else:
        pool = Pool(processes=num_workers)
        iterable = pool.imap_unordered(_tile_stats, tasks)

    for result in tqdm(iterable, total=len(tasks), desc="Computing norm", unit="tile"):
        if result is None:
            continue
        tile_mean_np, tile_var_np = result
        tile_mean = torch.from_numpy(tile_mean_np).to(torch.float64)
        tile_var = torch.from_numpy(tile_var_np).to(torch.float64)

        if count == 0:
            means = tile_mean
            m2 = tile_var
            count = 1
        else:
            delta = tile_mean - means
            total = count + 1
            means = means + delta / total
            m2 = m2 + tile_var + (delta ** 2) * (count / total)
            count = total

    if pool is not None:
        pool.close()
        pool.join()

    if count == 0:
        raise RuntimeError("No tiles were successfully read; cannot compute norm.")

    var = m2 / count
    std = torch.sqrt(var.clamp_min(0))
    out = {
        "bands": list(channel_names),
        "mean": means.to(torch.float64).tolist(),
        "std": std.to(torch.float64).tolist(),
    }
    if sensor == "s1":
        out["units"] = units
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor", default="s2", choices=sorted(SENSORS))
    p.add_argument("--root", type=Path, required=True, help="directory of Major-TOM shards")
    p.add_argument("--glob", default="*.parquet")
    p.add_argument("--out", type=Path, required=True, help="NORM_s2l2a.json (s2) or NORM_s1.json (s1)")
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--s1_units", default=OUTPUT_UNITS_DEFAULT, choices=list(S1_UNITS),
                   help="must match the dataset's output_units")
    p.add_argument("--max_tiles", type=int, default=0, help="0 = all; 20k is plenty for S1")
    args = p.parse_args()

    bands = list(SENSORS[args.sensor]["bands"])
    extra = SENSORS[args.sensor]["extra"]

    units = args.s1_units if args.sensor == "s1" else "n/a"
    print(f"Sensor {args.sensor}: bands={bands} + derived={list(extra)} units={units}")
    stats = compute_mean_std(
        root=args.root,
        glob_pattern=args.glob,
        bands=bands,
        num_workers=args.num_workers,
        sensor=args.sensor,
        max_tiles=args.max_tiles,
        units=args.s1_units,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(stats, f, indent=4)
    print(f"Wrote: {args.out}")


if __name__ == "__main__":
    main()