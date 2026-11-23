"""Embedding cache and tile coordinates.

The cache holds one fp16 row per tile (crops of the same tile are mean-pooled)
and a ``meta.parquet`` with the tile identity in the same row order.
"""
import glob
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tqdm import tqdm

EMB_COLUMN = "embedding"
KEY_COLUMNS = ["grid_cell", "timestamp"]        # tile identity = training join key
META_COLUMNS = KEY_COLUMNS + ["product_id"]

GRID_CELL_COLUMNS = ["grid_cell", "name"]
LAT_COLUMNS = ["centre_lat", "center_lat", "latitude", "lat"]
LON_COLUMNS = ["centre_lon", "center_lon", "longitude", "lon"]
GEOMETRY_COLUMNS = ["geometry", "geom"]


def list_parquets(path):
    """A parquet file, a directory (searched recursively) or a glob -> sorted files."""
    path = os.path.expanduser(os.path.expandvars(str(path)))
    if any(c in path for c in "*?["):
        files = sorted(glob.glob(path, recursive=True))
    elif os.path.isdir(path):
        files = [str(f) for f in sorted(Path(path).glob("**/*.parquet"))]
    else:
        files = [path]
    if not files:
        raise FileNotFoundError(f"no parquet files under {path}")
    return files


def open_field(path, n):
    """Read-only (N, D) fp16 view of a cached embedding field."""
    d = os.path.getsize(path) // (2 * n)
    return np.memmap(path, dtype=np.float16, mode="r", shape=(n, d))


def _rows_2d(arr, n_rows):
    flat = np.array(arr.values.to_numpy(zero_copy_only=False), dtype=np.float32)   # writable copy for torch
    if flat.size % n_rows:
        raise ValueError("embeddings must all have the same dimension")
    return flat.reshape(n_rows, -1)


def build_cache(shards, bin_path, meta_path, device, read_batch=50_000):
    """Mean-pool crop embeddings per tile into an fp16 memmap + meta.parquet.

    Two streaming passes: the keys assign each crop a tile id, then the embeddings
    are scatter-added per tile. Returns (N, D).
    """
    key_to_id, keys, ids = {}, [], []
    for p in tqdm(shards, desc="tile keys", unit="file"):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=read_batch, columns=META_COLUMNS):
            cols = [batch.column(c).to_pylist() for c in KEY_COLUMNS]
            pid = batch.column("product_id").to_pylist()
            gid = np.empty(len(pid), dtype=np.int64)
            for i in range(len(pid)):
                k = tuple(c[i] for c in cols)
                g = key_to_id.get(k)
                if g is None:
                    g = key_to_id[k] = len(keys)
                    keys.append(k + (pid[i],))
                gid[i] = g
            ids.append(gid)
    ids = np.concatenate(ids)
    n = len(keys)

    first = next(pq.ParquetFile(shards[0]).iter_batches(batch_size=1, columns=[EMB_COLUMN]))
    d = _rows_2d(first.column(0), 1).shape[1]
    print(f"{len(ids):,} crops -> {n:,} tiles x {d}")
    total = torch.zeros(n, d, dtype=torch.float32, device=device)
    count = torch.zeros(n, dtype=torch.float32, device=device)
    offset = 0
    for p in tqdm(shards, desc="embeddings", unit="file"):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=read_batch, columns=[EMB_COLUMN]):
            b = batch.num_rows
            emb = torch.from_numpy(_rows_2d(batch.column(0), b)).to(device)
            g = torch.as_tensor(ids[offset:offset + b], device=device)
            total.scatter_add_(0, g.unsqueeze(1).expand(-1, d), emb)
            count.scatter_add_(0, g, torch.ones(b, dtype=torch.float32, device=device))
            offset += b

    mm = np.memmap(bin_path, dtype=np.float16, mode="w+", shape=(n, d))
    mm[:] = (total / count.unsqueeze(1)).half().cpu().numpy()
    mm.flush()
    cols = list(zip(*keys))
    pq.write_table(pa.table({c: list(cols[j]) for j, c in enumerate(META_COLUMNS)}), meta_path)
    return n, d


def stage(name, path, build):
    """Run ``build(tmp_path)`` unless ``path`` exists, then publish it atomically."""
    if os.path.exists(path):
        print(f"[{name}] cached: {path}")
        return
    t0 = time.time()
    print(f"[{name}] ...")
    build(path + ".tmp")
    os.replace(path + ".tmp", path)
    print(f"[{name}] done in {(time.time() - t0) / 60:.1f} min")


def ensure_cache(embeddings, cache_dir, device):
    """Build (once) and load the tile cache. Returns (meta DataFrame, path of the raw fp16 field)."""
    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "meta.parquet")
    field_path = os.path.join(cache_dir, "raw.f16")

    def build(tmp):
        build_cache(list_parquets(embeddings), tmp, meta_path + ".tmp", device)
        os.replace(meta_path + ".tmp", meta_path)
    stage("cache", field_path, build)
    return pq.read_table(meta_path).to_pandas(), field_path


def grid_cell_centres(grid_cells, dist_km=10.0, half_side_m=5000.0):
    """(lat, lon) of Major-TOM grid cells, computed from their names (e.g. "915U_187L").

    Rows are spaced ``dist_km`` along the meridian from the equator; each row is
    split into ``ceil(circumference / dist_km)`` columns from the prime meridian.
    A cell's footprint starts at its bottom-left corner in the corner's UTM zone,
    so the centre is that corner shifted by ``half_side_m`` east and north. This
    matches the footprints of Major-TOM's spatial grid within 1 m for 99.8% of
    cells (within 1 km for the rest).
    """
    from pyproj import Transformer
    earth_radius_km = 6378.137
    parts = pd.Series(np.asarray(grid_cells, dtype=object)).astype(str).str.extract(r"^(\d+)([UD])_(\d+)([RL])$")
    ok = parts[0].notna().to_numpy()
    row = np.where(ok, pd.to_numeric(parts[0]).fillna(0).to_numpy() * np.where(parts[1] == "U", 1, -1), 0)
    col = np.where(ok, pd.to_numeric(parts[2]).fillna(0).to_numpy() * np.where(parts[3] == "R", 1, -1), 0)
    lat0 = row * 180 / math.ceil(math.pi * earth_radius_km / dist_km)
    n_cols = np.ceil(2 * np.pi * earth_radius_km * np.cos(np.radians(lat0)) / dist_km)
    lon0 = (col * 360 / n_cols + 180) % 360 - 180
    zone = np.floor((lon0 + 180) / 6).astype(int) % 60 + 1
    lat, lon = np.full(len(row), np.nan), np.full(len(row), np.nan)
    for z in np.unique(zone[ok]):
        for south in (False, True):
            m = ok & (zone == z) & ((lat0 < 0) == south)
            if m.any():
                epsg = (32700 if south else 32600) + int(z)
                x, y = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon0[m], lat0[m])
                lon[m], lat[m] = Transformer.from_crs(epsg, 4326, always_xy=True).transform(x + half_side_m, y + half_side_m)
    return lat, lon


def _pick(names, candidates):
    return next((c for c in candidates if c in names), None)


def _centroids(geometry):
    """(lon, lat) centroids of WKB/WKT footprints."""
    import shapely
    vals = geometry.to_numpy()
    first = next((v for v in vals if v is not None), None)
    geoms = (shapely.from_wkb(vals) if isinstance(first, (bytes, bytearray))
             else shapely.from_wkt(vals) if isinstance(first, str) else vals)
    c = shapely.centroid(geoms)
    return shapely.get_x(c).astype("float64"), shapely.get_y(c).astype("float64")


def load_coordinates(grid_cells, coords):
    """(lat, lon) per tile, joined on grid cell from a coordinate parquet.

    ``coords`` is any parquet (file, directory or glob) with a grid-cell column and
    either centre lat/lon or WKB footprints. Tiles without a match get NaN.
    """
    files = []
    for f in list_parquets(coords):
        names = set(pq.ParquetFile(f).schema_arrow.names)
        if _pick(names, GRID_CELL_COLUMNS) and (
                (_pick(names, LAT_COLUMNS) and _pick(names, LON_COLUMNS))
                or _pick(names, GEOMETRY_COLUMNS)):
            files.append(f)
    if not files:
        raise ValueError(f"no parquet under {coords} has a grid cell and coordinates")

    names = set(pq.ParquetFile(files[0]).schema_arrow.names)
    cell, lat_c, lon_c = _pick(names, GRID_CELL_COLUMNS), _pick(names, LAT_COLUMNS), _pick(names, LON_COLUMNS)
    geom_c = None if (lat_c and lon_c) else _pick(names, GEOMETRY_COLUMNS)
    cols = [cell, lat_c, lon_c] if geom_c is None else [cell, geom_c]
    table = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in files], ignore_index=True)
    table = table.drop_duplicates(cell).set_index(cell)
    if geom_c is None:
        lat_by_cell, lon_by_cell = table[lat_c].astype("float64"), table[lon_c].astype("float64")
    else:
        lon, lat = _centroids(table[geom_c])
        lat_by_cell, lon_by_cell = pd.Series(lat, table.index), pd.Series(lon, table.index)

    cells = pd.Series(np.asarray(grid_cells))
    lat = cells.map(lat_by_cell).to_numpy(dtype="float64")
    lon = cells.map(lon_by_cell).to_numpy(dtype="float64")
    matched = np.isfinite(lat).mean()
    print(f"coordinates for {matched:.2%} of tiles")
    if matched < 0.99:
        print("  WARNING: many tiles have no coordinates; they will not be regularised")
    return lat, lon
