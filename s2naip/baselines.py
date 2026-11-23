"""Random and Urban keep-lists of the S2-NAIP pool (a s2naip.curate work dir after its merge step).

    python -m s2naip.baselines random --work $W
    python -m s2naip.baselines urban  --work $W --raster data/rasters/worldcover_100m.tif

random  B = round(frac x N) images drawn uniformly without replacement (seed 42).
urban   the B images whose tile has the largest built-up fraction: share of the valid ESA WorldCover
        pixels (python -m baselines.rasters --source worldcover) of the 640 m tile footprint that are
        built-up (class 50). Every date of a tile shares its score; ties are broken by a seeded random
        order of the tiles, so the dates of a tile stay together.
Writes <work>/lists/{random,urban}_<tag>.parquet.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .common import KEYS, log, write_keep_list

TILE_M = 640.0


def load(W: Path):
    N = json.loads((W / "meta.json").read_text())["N"]
    return N, {c: np.load(W / f"keys_{c}.npy", mmap_mode="r") for c in KEYS}


def write(W: Path, name: str, tag: str, keys: dict, keep: np.ndarray):
    fn = W / "lists" / f"{name}_{tag}.parquet"
    write_keep_list(fn, *(np.asarray(keys[c][keep]) for c in KEYS))
    log(f"-> {fn}: {len(keep):,} images")


def cmd_random(args):
    W = Path(args.work)
    N, keys = load(W)
    B = int(round(args.frac * N))
    keep = np.sort(np.random.default_rng(args.seed).choice(N, B, replace=False)).astype(np.int64)
    write(W, "random", args.rows_tag, keys, keep)


def tile_windows(proj, col, row, ds):
    """Raster window (r_lo, r_hi, c_lo, c_hi) of each tile footprint: bbox of its 4 corners in lon / lat."""
    from pyproj import Transformer
    x0 = col.astype(np.float64) * TILE_M
    y1 = -row.astype(np.float64) * TILE_M
    xs = np.stack([x0, x0 + TILE_M, x0, x0 + TILE_M], 1)
    ys = np.stack([y1, y1, y1 - TILE_M, y1 - TILE_M], 1)
    lon = np.empty_like(xs)
    lat = np.empty_like(ys)
    for p in np.unique(proj):
        m = proj == p
        tr = Transformer.from_crs(f"EPSG:{int(p)}", "EPSG:4326", always_xy=True)
        lon[m], lat[m] = tr.transform(xs[m], ys[m])
    inv = ~ds.transform
    c = inv.a * lon + inv.b * lat + inv.c
    r = inv.d * lon + inv.e * lat + inv.f
    return (np.floor(r.min(1)).astype(np.int64), np.floor(r.max(1)).astype(np.int64) + 1,
            np.floor(c.min(1)).astype(np.int64), np.floor(c.max(1)).astype(np.int64) + 1)


def integral(a: np.ndarray) -> np.ndarray:
    s = np.zeros((a.shape[0] + 1, a.shape[1] + 1), np.uint32)
    np.cumsum(a, axis=0, dtype=np.uint32, out=s[1:, 1:])
    np.cumsum(s[1:, 1:], axis=1, dtype=np.uint32, out=s[1:, 1:])
    return s


def box(s, r0, r1, c0, c1):
    return s[r1, c1].astype(np.int64) - s[r0, c1] - s[r1, c0] + s[r0, c0]


def cmd_urban(args):
    import rasterio
    from rasterio.windows import Window
    W = Path(args.work)
    N, keys = load(W)
    proj = np.asarray(keys["projection"]).astype(np.int64)
    col, row = np.asarray(keys["col"]).astype(np.int64), np.asarray(keys["row"]).astype(np.int64)
    assert proj.min() >= 32601 and proj.max() <= 32660, "expected UTM north zones (EPSG:326xx)"
    packed = ((proj - 32600) << 44) | ((col & 0x3FFFFF) << 22) | (row & 0x3FFFFF)
    ut, first, inv_t = np.unique(packed, return_index=True, return_inverse=True)
    del packed
    T = len(ut)
    log(f"{N:,} images on {T:,} tiles")
    tp, tc, tr_ = proj[first], col[first], row[first]
    want = np.array(sorted(int(x) for x in args.urban_classes.split(",")))
    with rasterio.open(args.raster) as ds:
        assert ds.crs.to_epsg() == 4326, ds.crs
        r0, r1, c0, c1 = tile_windows(tp, tc, tr_, ds)
        R0, R1 = max(int(r0.min()), 0), min(int(r1.max()), ds.height)
        C0, C1 = max(int(c0.min()), 0), min(int(c1.max()), ds.width)
        band = ds.read(1, window=Window(C0, R0, C1 - C0, R1 - R0))
        nod = ds.nodata
    valid = band != (nod if nod is not None else 0)
    built = np.isin(band, want) & valid
    del band
    sv, sb = integral(valid), integral(built)
    del valid, built
    rr0, rr1 = np.clip(r0 - R0, 0, R1 - R0), np.clip(r1 - R0, 0, R1 - R0)
    cc0, cc1 = np.clip(c0 - C0, 0, C1 - C0), np.clip(c1 - C0, 0, C1 - C0)
    nv, nb = box(sv, rr0, rr1, cc0, cc1), box(sb, rr0, rr1, cc0, cc1)
    tscore = np.where(nv > 0, nb / np.maximum(nv, 1), np.nan)
    score = tscore[inv_t]
    B = int(round(args.frac * N))
    tie = np.random.default_rng(args.seed).random(T)[inv_t]          # per tile: a tile's dates stay together
    s = np.where(np.isfinite(score), score, -1.0)
    order = np.lexsort((tie, -s))
    keep = np.sort(order[:B])
    assert np.isfinite(score[keep]).all(), "fewer scored images than the budget"
    log(f"built-up fraction at the cut {float(score[order[B - 1]]):.4f}; {len(np.unique(inv_t[keep])):,} tiles kept")
    write(W, "urban", args.rows_tag, keys, keep)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["random", "urban"])
    ap.add_argument("--work", required=True, help="s2naip.curate work dir (after merge)")
    ap.add_argument("--frac", type=float, default=0.01)
    ap.add_argument("--rows-tag", default="1pct")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--raster", help="WorldCover GeoTIFF in EPSG:4326 (urban)")
    ap.add_argument("--urban-classes", default="50")
    args = ap.parse_args()
    if args.method == "urban" and not args.raster:
        ap.error("urban needs --raster")
    {"random": cmd_random, "urban": cmd_urban}[args.method](args)


if __name__ == "__main__":
    main()
