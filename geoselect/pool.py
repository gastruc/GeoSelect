"""Land pool: the Major-TOM grid cells whose footprint contains land.

    python -m geoselect.pool --cells EMB_OR_IMAGE_SHARDS --worldcover worldcover_100m.tif --out land_pool.parquet

A cell is kept when at least one ESA WorldCover pixel of its 10.68 km footprint is not 0 (no
data, i.e. open sea), or when the raster has no pixel there. Open-sea tiles (a third of Major-TOM)
are never selected, so python -m geoselect.extract --keep skips them. Land is a property of the
footprint, so the same pool applies to Sentinel-1. The 100 m WorldCover raster is built by
python -m baselines.rasters.
"""
import argparse

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .embeddings import grid_cell_centres, list_parquets

HALF_SIDE_M = 10680 / 2
STRIP_ROWS = 600


def land_mask(lat, lon, raster):
    """Per centre: does the footprint hold a non-zero pixel (or no pixel at all)?"""
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(raster) as src:
        tr, (H, W) = src.transform, src.shape
        hl = HALF_SIDE_M / 111320.0
        hlo = HALF_SIDE_M / (111320.0 * np.maximum(np.cos(np.radians(lat)), 0.05))
        r0 = np.clip(((tr.f - (lat + hl)) / -tr.e).astype(int), 0, H - 1)
        r1 = np.clip(((tr.f - (lat - hl)) / -tr.e).astype(int) + 1, 1, H)
        c0 = ((lon - hlo - tr.c) / tr.a).astype(int)
        c1 = ((lon + hlo - tr.c) / tr.a).astype(int) + 1
        keep = np.ones(len(lat), dtype=bool)
        strip = r0 // STRIP_ROWS
        for s in np.unique(strip):
            idx = np.flatnonzero(strip == s)
            top = r0[idx].min()
            a = src.read(1, window=Window(0, top, W, r1[idx].max() - top))
            for j in idx:
                win = a[r0[j] - top:r1[j] - top][:, np.arange(c0[j], c1[j]) % W]
                keep[j] = win.size == 0 or (win != 0).any()
    return keep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cells", required=True, help="parquet shards with a grid_cell column (embeddings or images)")
    p.add_argument("--worldcover", required=True, help="ESA WorldCover raster (EPSG:4326, 0 = no data)")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    cells = np.unique(np.concatenate([pq.read_table(f, columns=["grid_cell"]).column("grid_cell").to_numpy()
                                      for f in list_parquets(args.cells)]).astype(str))
    lat, lon = grid_cell_centres(cells)
    ok = np.isfinite(lat)
    keep = np.ones(len(cells), dtype=bool)
    keep[ok] = land_mask(lat[ok], lon[ok], args.worldcover)
    pq.write_table(pa.table({"grid_cell": cells[keep]}), args.out)
    print(f"{keep.sum():,} of {len(cells):,} grid cells contain land -> {args.out}")


if __name__ == "__main__":
    main()
