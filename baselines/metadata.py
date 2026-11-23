"""Geographic and metadata baselines (paper Sec. 4.2).

    python -m baselines.metadata --tiles MAJOR_TOM_SHARDS --coords MT_grid_10km_global.parquet \\
        --out OUT --methods uniform,europe,urban,climate,landcover,soil --fractions 0.01 \\
        --climate_raster koppen.tif --landcover_raster worldcover.tif --soil_raster soilgrids.tif

Geographic priors
    uniform     equal share of the budget per 5-degree lat/lon bin
    europe      uniform draw inside 25W-45E, 34-72N (the whole region if the budget exceeds it)
    urban       tiles with the largest built-up fraction (WorldCover class 50)
Metadata stratification (equal share per class, capped by class size, overflow redistributed)
    climate     Köppen-Geiger zone
    landcover   ESA WorldCover class
    soil        SoilGrids WRB class

A tile's class is the majority over its ~10.68 km footprint; tiles without one
form their own class. Rasters come from ``python -m baselines.rasters``; tile
centres from Major-TOM's grid (``--coords``, the centre_lat/lon of
MT_grid_10km_global.parquet) or, without it, from the grid-cell names. Budgets are
fractions of the archive rows read from --tiles. ``--strategies proportional``
also writes stratified lists that keep each class at the archive rate
(``<method>_proportional_<fraction>.parquet``).

Random draws come from ONE generator seeded with --seed and consumed in the
order of --methods, then strategies, then --fractions: a list depends on the
lists drawn before it in the same command, so re-running the exact command of
the README regenerates the released lists. Per-tile attributes are cached in
OUT/cache/tiles.parquet.
"""
import argparse
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from tqdm import tqdm

from geoselect import keeplists
from geoselect.embeddings import grid_cell_centres, list_parquets, load_coordinates

TIMESTAMP_COLUMNS = ["timestamp", "product_datetime", "sensing_time"]
EUROPE_BBOX = (-25.0, 34.0, 45.0, 72.0)     # lon_min, lat_min, lon_max, lat_max
URBAN_CLASSES = (50,)                        # WorldCover built-up
TILE_SIZE_M = 10680.0                        # Major-TOM footprint (1068 px x 10 m)
RASTER_MAX_GB = 6.0                          # read rasters into RAM below this size
RASTERS = {"climate": "climate_raster", "landcover": "landcover_raster", "soil": "soil_raster"}


def load_tiles(shards, coords):
    """One row per archive row: grid_cell, timestamp, product_id, lat, lon."""
    names = set(pq.ParquetFile(shards[0]).schema_arrow.names)
    ts = next(c for c in TIMESTAMP_COLUMNS if c in names)
    cols = ["grid_cell", ts] + [c for c in ("product_id", "centre_lat", "centre_lon") if c in names]
    df = pd.concat([pq.read_table(f, columns=cols).to_pandas() for f in tqdm(shards, desc="tiles")],
                   ignore_index=True).rename(columns={ts: "timestamp"})
    if "product_id" not in df:
        df["product_id"] = None
    if coords:
        df["lat"], df["lon"] = load_coordinates(df["grid_cell"], coords)
    elif "centre_lat" in df:
        df["lat"], df["lon"] = df.pop("centre_lat").astype("float64"), df.pop("centre_lon").astype("float64")
    else:
        df["lat"], df["lon"] = grid_cell_centres(df["grid_cell"])
    return df


def bin_of(lat, lon, bin_deg):
    """Lat/lon bin id per tile (-1 without coordinates)."""
    labels = np.full(lat.shape[0], -1, dtype=np.int64)
    ok = np.isfinite(lat) & np.isfinite(lon)
    lat_bin = np.floor((np.clip(lat[ok], -90.0, 90.0 - 1e-9) + 90.0) / bin_deg).astype(np.int64)
    lon_bin = np.floor(((lon[ok] + 180.0) % 360.0) / bin_deg).astype(np.int64)
    labels[ok] = lat_bin * int(np.ceil(360.0 / bin_deg)) + lon_bin
    return labels


def _footprint_windows(ds, la, lo):
    """Raster (row, col) windows of the tile footprints, in the raster's CRS."""
    from rasterio.warp import transform
    half = TILE_SIZE_M / 2.0
    dlat = half / 111_320.0
    dlon = half / (111_320.0 * np.cos(np.radians(np.clip(la, -89.9, 89.9))))
    cx = np.stack([lo - dlon, lo + dlon], axis=1)
    cy = np.stack([la + dlat, la - dlat], axis=1)
    if ds.crs is not None and ds.crs.to_epsg() != 4326:
        xa, ya = transform("EPSG:4326", ds.crs, cx[:, 0].tolist(), cy[:, 0].tolist())
        xb, yb = transform("EPSG:4326", ds.crs, cx[:, 1].tolist(), cy[:, 1].tolist())
        cx, cy = np.stack([xa, xb], axis=1), np.stack([ya, yb], axis=1)
    inv = ~ds.transform
    col = inv.a * cx + inv.b * cy + inv.c
    row = inv.d * cx + inv.e * cy + inv.f
    H, W = ds.height, ds.width
    return (np.clip(np.floor(row.min(axis=1)).astype(np.int64), 0, H - 1),
            np.clip(np.floor(row.max(axis=1)).astype(np.int64) + 1, 1, H),
            np.clip(np.floor(col.min(axis=1)).astype(np.int64), 0, W - 1),
            np.clip(np.floor(col.max(axis=1)).astype(np.int64) + 1, 1, W))


def _footprints(lat, lon, raster_path, reduce, fill):
    """Apply ``reduce(valid pixel values)`` over each tile's footprint in the raster."""
    import rasterio
    from rasterio.windows import Window
    out = np.full(lat.shape[0], fill)
    ok = np.where(np.isfinite(lat) & np.isfinite(lon))[0]
    with rasterio.open(raster_path) as ds:
        r0, r1, c0, c1 = _footprint_windows(ds, lat[ok].astype(np.float64), lon[ok].astype(np.float64))
        in_ram = ds.height * ds.width * np.dtype(ds.dtypes[0]).itemsize <= RASTER_MAX_GB * 1e9
        band = ds.read(1) if in_ram else None
        for i in tqdm(range(ok.size), desc=os.path.basename(raster_path), mininterval=10):
            a, b, c, d = int(r0[i]), int(r1[i]), int(c0[i]), int(c1[i])
            if b <= a or d <= c:
                continue
            v = (band[a:b, c:d] if in_ram else ds.read(1, window=Window(c, a, d - c, b - a))).ravel()
            if ds.nodata is not None:
                v = v[v != ds.nodata]
            v = v[v >= 0]
            if v.size:
                out[ok[i]] = reduce(v)
    return out


def majority_class(lat, lon, raster_path):
    """Majority raster class over each footprint (ties -> lower id); -1 if none."""
    def majority(v):
        vals, counts = np.unique(v, return_counts=True)
        return int(vals[counts == counts.max()].min())
    return _footprints(lat, lon, raster_path, majority, -1).astype(np.int64)


def class_fraction(lat, lon, raster_path, classes):
    """Fraction of each footprint's valid pixels in ``classes``; NaN if none."""
    want = np.array(sorted(classes), dtype=np.int64)
    return _footprints(lat, lon, raster_path, lambda v: float(np.isin(v, want).sum()) / v.size, np.nan)


def allocate(budget, capacities):
    """Split ``budget`` as equally as possible, capped by each capacity, overflow redistributed."""
    capacities = capacities.astype(np.int64)
    alloc = np.zeros(len(capacities), dtype=np.int64)
    remaining = min(int(budget), int(capacities.sum()))
    while remaining > 0:
        active = np.where(capacities - alloc > 0)[0]
        if active.size == 0:
            break
        share = remaining // active.size
        if share == 0:
            alloc[active[:remaining]] += 1
            break
        give = np.minimum(share, (capacities - alloc)[active])
        alloc[active] += give
        remaining -= int(give.sum())
    return alloc


def stratified(labels, n_keep, rng, balanced=True):
    """Row indices keeping ``n_keep`` tiles across classes: equal shares (balanced) or proportional."""
    uniq, inv = np.unique(labels, return_inverse=True)
    sizes = np.bincount(inv, minlength=uniq.size).astype(np.int64)
    if balanced:
        budget = allocate(n_keep, sizes)
    else:
        budget = np.minimum(sizes, np.rint(n_keep / sizes.sum() * sizes).astype(np.int64))
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(uniq.size))
    ends = np.searchsorted(inv[order], np.arange(uniq.size), side="right")
    keep = np.zeros(labels.shape[0], dtype=bool)
    for k in range(uniq.size):
        members = order[starts[k]:ends[k]]
        if budget[k] > 0:
            keep[members if budget[k] >= members.size else rng.choice(members, int(budget[k]), replace=False)] = True
    return np.flatnonzero(keep)


def select(method, tiles, frac, rng, bin_deg, strategy="balanced"):
    """Row indices of the ``method`` keep-list at budget ``frac`` of the archive."""
    n = len(tiles)
    lat, lon = tiles["lat"].to_numpy(), tiles["lon"].to_numpy()
    target = int(round(frac * n))
    if method == "urban":
        score = tiles["builtup"].to_numpy()
        valid = np.flatnonzero(np.isfinite(score))
        order = valid[np.argsort(score[valid], kind="stable")[::-1]]
        return np.sort(order[:min(valid.size, target)])
    if method == "europe":
        w, s, e, nn = EUROPE_BBOX
        pool = np.flatnonzero(np.isfinite(lat) & (lon >= w) & (lon <= e) & (lat >= s) & (lat <= nn))
        return pool[stratified(np.zeros(pool.size, np.int64), min(pool.size, target), rng, balanced=False)]
    labels = bin_of(lat, lon, bin_deg) if method == "uniform" else tiles[method].to_numpy().copy()
    if (labels >= 0).any():
        labels[labels < 0] = labels.max() + 1        # tiles without a class form their own
    else:
        labels[:] = 0
    return stratified(labels, target, rng, balanced=strategy == "balanced")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tiles", required=True, help="Major-TOM shards (or any parquet with grid_cell + timestamp)")
    p.add_argument("--coords", "--latlon_map", dest="coords",
                   help="parquet with grid_cell + centre_lat/lon, e.g. Major-TOM's MT_grid_10km_global.parquet "
                        "(used for the paper); by default taken from the shards or computed from the grid-cell names")
    p.add_argument("--out", required=True)
    p.add_argument("--methods", default="uniform,europe,urban,climate,landcover,soil")
    p.add_argument("--fractions", default="0.1")
    p.add_argument("--climate_raster", help="Köppen-Geiger GeoTIFF")
    p.add_argument("--landcover_raster", help="ESA WorldCover GeoTIFF (also used by urban)")
    p.add_argument("--soil_raster", help="SoilGrids WRB GeoTIFF")
    p.add_argument("--strategies", default="balanced",
                   help="stratified methods: balanced and/or proportional (europe and urban ignore it)")
    p.add_argument("--bin_deg", type=float, default=5.0, help="bin size of the uniform baseline")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    if set(strategies) - {"balanced", "proportional"}:
        p.error("--strategies takes balanced and/or proportional")
    fractions = [float(f) for f in args.fractions.split(",") if f.strip()]
    cache = os.path.join(args.out, "cache", "tiles.parquet")
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    tiles = pd.read_parquet(cache) if os.path.exists(cache) else load_tiles(list_parquets(args.tiles), args.coords)

    lat, lon = tiles["lat"].to_numpy(), tiles["lon"].to_numpy()
    for m in methods:
        need = "landcover" if m == "urban" else m
        if need in RASTERS and not getattr(args, RASTERS[need]):
            p.error(f"{m} needs --{RASTERS[need]}")
        if m in RASTERS and m not in tiles:
            tiles[m] = majority_class(lat, lon, getattr(args, RASTERS[m]))
        if m == "urban" and "builtup" not in tiles:
            tiles["builtup"] = class_fraction(lat, lon, args.landcover_raster, URBAN_CLASSES)
    tiles.to_parquet(cache + ".tmp", index=False)
    os.replace(cache + ".tmp", cache)

    rng = np.random.default_rng(args.seed)
    for m in methods:
        for strategy in (strategies if m not in ("urban", "europe") else ["balanced"]):
            name = m if strategy == "balanced" else f"{m}_{strategy}"
            print(f"\n{name}")
            keeplists.write(args.out, name, tiles,
                            [(f, select(m, tiles, f, rng, args.bin_deg, strategy)) for f in fractions], len(tiles))


if __name__ == "__main__":
    main()
