"""Download the rasters the metadata baselines need (run once, with internet).

    python -m baselines.rasters --out_dir data/rasters --koppen_zip koppen_geiger_tif.zip

  koppen      Köppen-Geiger 1991-2020, 1 km, extracted from the Beck et al. (2023)
              GeoTIFF zip                              -> koppen_1991_2020_1km.tif
  soil        SoilGrids WRB most probable class (ISRIC WMS) -> soilgrids_wrb_1000m.tif
  worldcover  ESA WorldCover v200 (2021), mode-aggregated from 10 m -> worldcover_100m.tif

Each is a global EPSG:4326 GeoTIFF (0 = nodata) plus a class legend json. Runs are
resumable. ``--bbox`` restricts soil and WorldCover to a region, e.g. to test.
"""

import argparse
import io
import json
import os
import re
import tempfile
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import requests
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

# GDAL /vsicurl tuning for the WorldCover COGs on S3 (range reads, no dir list).
os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN", "EMPTY_DIR")
os.environ.setdefault("CPL_VSIL_CURL_ALLOWED_EXTENSIONS", ".tif")
os.environ.setdefault("GDAL_HTTP_MULTIRANGE", "YES")
os.environ.setdefault("VSI_CACHE", "TRUE")
# Cap GDAL's decompressed-block cache: it defaults to 5% of physical RAM, which
# balloons to many GB on big-RAM nodes and, ×workers, triggers OOM kills.
os.environ.setdefault("GDAL_CACHEMAX", "256")  # MB


# ---------------------------------------------------------------------------
# Legends (integer class code -> name). Vote works on the codes; names are for
# reporting only.
# ---------------------------------------------------------------------------
KOPPEN_LEGEND = {i + 1: n for i, n in enumerate([
    "Af", "Am", "Aw", "BWh", "BWk", "BSh", "BSk", "Csa", "Csb", "Csc",
    "Cwa", "Cwb", "Cwc", "Cfa", "Cfb", "Cfc", "Dsa", "Dsb", "Dsc", "Dsd",
    "Dwa", "Dwb", "Dwc", "Dwd", "Dfa", "Dfb", "Dfc", "Dfd", "ET", "EF"])}

WORLDCOVER_LEGEND = {
    10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland",
    50: "Built-up", 60: "Bare/sparse vegetation", 70: "Snow and ice",
    80: "Permanent water bodies", 90: "Herbaceous wetland", 95: "Mangroves",
    100: "Moss and lichen"}

# ISRIC SoilGrids WRB MostProbable classes, in the alphabetical GetCapabilities
# order (1-based). Codes are what matter for the vote; confirm names against the
# official ISRIC legend if you need exact labels.
SOILGRIDS_LEGEND = {i + 1: n for i, n in enumerate([
    "Acrisols", "Albeluvisols", "Alisols", "Andosols", "Arenosols", "Calcisols",
    "Cambisols", "Chernozems", "Cryosols", "Durisols", "Ferralsols", "Fluvisols",
    "Gleysols", "Gypsisols", "Histosols", "Kastanozems", "Leptosols", "Lixisols",
    "Luvisols", "Nitisols", "Phaeozems", "Planosols", "Plinthosols", "Podzols",
    "Regosols", "Solonchaks", "Solonetz", "Stagnosols", "Umbrisols", "Vertisols"])}

GTIFF_OPTS = dict(driver="GTiff", tiled=True, blockxsize=512, blockysize=512,
                  compress="DEFLATE", predictor=1, BIGTIFF="YES")


def _write_legend(out_dir, name, legend, meta):
    with open(os.path.join(out_dir, f"{name}_legend.json"), "w") as f:
        json.dump({"nodata": 0, "classes": {str(k): v for k, v in legend.items()},
                   **meta}, f, indent=2)


# ---------------------------------------------------------------------------
# Köppen — extract one GeoTIFF from the provided zip
# ---------------------------------------------------------------------------
def do_koppen(args):
    member = f"{args.koppen_period}/koppen_geiger_0p00833333.tif"
    out = os.path.join(args.out_dir, f"koppen_{args.koppen_period}_1km.tif")
    if os.path.exists(out) and not args.overwrite:
        print(f"[koppen] {out} exists — skip (use --overwrite).")
        return out
    print(f"[koppen] extracting {member} from {args.koppen_zip}")
    with zipfile.ZipFile(args.koppen_zip) as z:
        names = z.namelist()
        if member not in names:
            cand = [n for n in names if n.endswith("koppen_geiger_0p00833333.tif")]
            raise SystemExit(
                f"[koppen] {member} not in zip. Available 1km periods:\n  "
                + "\n  ".join(sorted(n.rsplit('/', 1)[0] for n in cand)))
        with z.open(member) as src, open(out, "wb") as dst:
            dst.write(src.read())
    with rasterio.open(out) as ds:
        print(f"[koppen] {out}  {ds.width}x{ds.height} {ds.dtypes[0]} "
              f"crs={ds.crs} nodata={ds.nodata}")
    _write_legend(args.out_dir, "koppen",
                  KOPPEN_LEGEND, {"source": "Beck et al. 2023", "period": args.koppen_period})
    return out


# ---------------------------------------------------------------------------
# Global output grid helper (shared by soil + worldcover)
# ---------------------------------------------------------------------------
def _grid(bbox, res_deg):
    """Return (transform, width, height, west, north) for an EPSG:4326 grid of
    pixel size ``res_deg`` covering ``bbox`` (minlon,minlat,maxlon,maxlat)."""
    w, s, e, n = bbox
    width = int(round((e - w) / res_deg))
    height = int(round((n - s) / res_deg))
    return from_origin(w, n, res_deg, res_deg), width, height, w, n


# ---------------------------------------------------------------------------
# SoilGrids — ISRIC WMS MostProbable, rendered tile by tile into a global grid
# ---------------------------------------------------------------------------
SOIL_WMS = "https://maps.isric.org/mapserv?map=/map/wrb.map"


def _wms_getmap(minlon, minlat, maxlon, maxlat, wpx, hpx, retries=4):
    """One SoilGrids MostProbable GetMap → (hpx,wpx) int16 array (0=nodata)."""
    params = {
        "service": "WMS", "version": "1.1.1", "request": "GetMap",
        "layers": "MostProbable", "styles": "", "srs": "EPSG:4326",
        "bbox": f"{minlon},{minlat},{maxlon},{maxlat}",
        "width": str(wpx), "height": str(hpx), "format": "image/tiff",
    }
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(SOIL_WMS, params=params, timeout=120)
            if r.headers.get("content-type", "").startswith("image") or \
               r.content[:2] in (b"II", b"MM"):
                with rasterio.open(io.BytesIO(r.content)) as ds:
                    return ds.read(1).astype(np.int16)
            last = r.content[:300]
        except Exception as e:  # noqa: BLE001
            last = str(e).encode()
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"WMS GetMap failed for bbox=({minlon},{minlat},{maxlon},{maxlat}): {last!r}")


def do_soil(args):
    res = args.soil_res / 111320.0  # metres → degrees (equatorial)
    # snap to a clean 1/n grid so pixels line up nicely
    res = 1.0 / round(1.0 / res)
    out = os.path.join(args.out_dir, f"soilgrids_wrb_{int(args.soil_res)}m.tif")
    transform, W, H, west, north = _grid(args.bbox, res)
    print(f"[soil] global grid {W}x{H} @ {res:.6f}° (~{args.soil_res:.0f} m) -> {out}")

    tp = args.tile_px
    if not os.path.exists(out) or args.overwrite:
        with rasterio.open(out, "w", height=H, width=W, count=1, dtype="int16",
                           crs="EPSG:4326", transform=transform, nodata=0, **GTIFF_OPTS):
            pass  # create empty (nodata-filled) file

    windows = [(r, c) for r in range(0, H, tp) for c in range(0, W, tp)]
    done_path = out + ".done"
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    t0 = time.time()
    with rasterio.open(out, "r+") as ds, open(done_path, "a") as donef:
        for i, (r0, c0) in enumerate(windows):
            tag = f"{r0}_{c0}"
            if tag in done and not args.overwrite:
                continue
            h = min(tp, H - r0)
            w = min(tp, W - c0)
            minlon = west + c0 * res
            maxlon = west + (c0 + w) * res
            maxlat = north - r0 * res
            minlat = north - (r0 + h) * res
            arr = _wms_getmap(minlon, minlat, maxlon, maxlat, w, h)
            if arr.shape != (h, w):  # be defensive about off-by-one from the server
                arr = arr[:h, :w]
            ds.write(arr, 1, window=Window(c0, r0, w, h))
            donef.write(tag + "\n"); donef.flush()
            if (i + 1) % 20 == 0 or i + 1 == len(windows):
                print(f"[soil] {i + 1}/{len(windows)} tiles  ({time.time() - t0:.0f}s)")
    _write_legend(args.out_dir, "soilgrids", SOILGRIDS_LEGEND,
                  {"source": "ISRIC SoilGrids WRB MostProbable", "res_m": args.soil_res})
    print(f"[soil] done -> {out}")
    return out


# ---------------------------------------------------------------------------
# WorldCover — stream S3 10 m tiles, MODE-aggregate to --wc-res, mosaic
# ---------------------------------------------------------------------------
WC_S3 = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
WC_PREFIX = "v200/2021/map/"
WC_CLASSES = np.array(list(WORLDCOVER_LEGEND.keys()), dtype=np.uint8)


def _list_worldcover_tiles():
    """List all v200/2021 tile keys via S3 ListBucketV2 (paginated)."""
    keys, token = [], None
    while True:
        params = {"list-type": "2", "prefix": WC_PREFIX, "max-keys": "1000"}
        if token:
            params["continuation-token"] = token
        r = requests.get(WC_S3, params=params, timeout=60)
        r.raise_for_status()
        txt = r.text
        keys += [k for k in _iter_between(txt, "<Key>", "</Key>") if k.endswith("_Map.tif")]
        if "<IsTruncated>true</IsTruncated>" in txt:
            token = _first_between(txt, "<NextContinuationToken>", "</NextContinuationToken>")
        else:
            break
    return sorted(keys)


def _iter_between(s, a, b):
    out, i = [], 0
    while True:
        j = s.find(a, i)
        if j < 0:
            return out
        k = s.find(b, j)
        out.append(s[j:k + len(b)].replace(a, "").replace(b, ""))
        i = k + len(b)


def _first_between(s, a, b):
    j = s.find(a)
    return s[j + len(a):s.find(b, j)] if j >= 0 else None


def _tile_sw_corner(key):
    """ESA_WorldCover_..._N48E006_Map.tif -> (lon_sw=6, lat_sw=48)."""
    m = re.search(r"([NS])(\d{2})([EW])(\d{3})", os.path.basename(key))
    if not m:
        raise ValueError(f"Cannot parse tile corner from {key}")
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lon, lat


def _mode_downsample(arr, f):
    """(H,W) uint8 with values in WC_CLASSES -> (H//f,W//f) per-block mode
    (ties → lower class id). Memory-frugal: sums over the two block axes without
    materialising the (…, f*f) copy, so peak ≈ one bool array the size of ``arr``.
    """
    H = (arr.shape[0] // f) * f
    W = (arr.shape[1] // f) * f
    a = arr[:H, :W].reshape(H // f, f, W // f, f)   # view, no copy/transpose
    best = np.zeros((H // f, W // f), np.int32)
    out = np.zeros((H // f, W // f), np.uint8)
    for cls in WC_CLASSES:                          # ascending → ties keep lower id
        cnt = (a == cls).sum(axis=(1, 3), dtype=np.int32)
        m = cnt > best
        out[m] = cls
        best[m] = cnt[m]
    return out


def _download_tile(key, dst, retries=4):
    """Stream one WorldCover tile from S3 to ``dst`` via requests. Robust where
    GDAL /vsicurl is blocked (e.g. a cluster HTTP proxy that requests honours but
    libcurl-in-GDAL does not). Returns True on success."""
    url = f"{WC_S3}/{key}"
    last = None
    for a in range(retries):
        try:
            with requests.get(url, stream=True, timeout=(30, 300)) as r:
                r.raise_for_status()
                with open(dst, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            return True
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(2 * (a + 1))
    print(f"[worldcover] download FAILED {key}: {last}", flush=True)
    return False


def _fetch_worldcover_tile(key, f, chunk_rows, tmp_dir=None):
    """Download one 10m tile (via requests → temp file), then mode-downsample by
    f in row-chunks from the local copy. ``chunk_rows`` is COARSE output rows per
    read → ``chunk_rows*f`` native rows, so keep it small to bound memory.
    Returns (lon_sw, lat_sw, coarse (uint8) array) or None on failure."""
    fd, tmp = tempfile.mkstemp(suffix=".tif", dir=tmp_dir)
    os.close(fd)
    try:
        if not _download_tile(key, tmp):
            return None
        with rasterio.open(tmp) as ds:
            H, W = ds.height, ds.width
            rows = []
            step = chunk_rows * f
            for r0 in range(0, (H // f) * f, step):
                h = min(step, (H // f) * f - r0)
                block = ds.read(1, window=Window(0, r0, (W // f) * f, h))
                rows.append(_mode_downsample(block, f))
            coarse = np.concatenate(rows, axis=0)
        lon, lat = _tile_sw_corner(key)
        return lon, lat, coarse
    except Exception as e:  # noqa: BLE001
        print(f"[worldcover] FAILED {key}: {e}", flush=True)
        return None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def do_worldcover(args):
    f = int(round(args.wc_res / 10.0))
    res = (1.0 / 12000.0) * f  # 10m native = 1/12000 deg; coarse = f * native
    out = os.path.join(args.out_dir, f"worldcover_{int(args.wc_res)}m.tif")
    transform, W, H, west, north = _grid(args.bbox, res)
    print(f"[worldcover] global grid {W}x{H} @ {res:.6f}° (~{args.wc_res:.0f} m), "
          f"downsample factor {f} -> {out}")

    keys = _list_worldcover_tiles()
    if tuple(args.bbox) != (-180.0, -90.0, 180.0, 90.0):  # restrict to bbox for testing/regional
        w, s, e, n = args.bbox
        kk = []
        for k in keys:
            lo, la = _tile_sw_corner(k)
            if lo + 3 > w and lo < e and la + 3 > s and la < n:
                kk.append(k)
        keys = kk
    print(f"[worldcover] {len(keys)} tiles to process")

    if not os.path.exists(out) or args.overwrite:
        with rasterio.open(out, "w", height=H, width=W, count=1, dtype="uint8",
                           crs="EPSG:4326", transform=transform, nodata=0, **GTIFF_OPTS):
            pass
    done_path = out + ".done"
    done = set(open(done_path).read().split()) if os.path.exists(done_path) else set()
    todo = [k for k in keys if os.path.basename(k) not in done or args.overwrite]
    print(f"[worldcover] {len(todo)} tiles to do ({len(keys) - len(todo)} already done); "
          f"streaming with {args.workers} workers (each tile is a full ~80 MB read, "
          f"~30-45 s) — first progress line in <1 min...", flush=True)

    tile_cpx = int(round(3.0 / res))  # coarse pixels per 3° tile side
    t0, n_ok, n_fail = time.time(), 0, 0
    with rasterio.open(out, "r+") as ds, open(done_path, "a") as donef, \
            ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(_fetch_worldcover_tile, k, f, args.chunk_rows, args.tmp_dir): k
                for k in todo}
        for i, fut in enumerate(as_completed(futs)):
            res_tile = fut.result()
            if res_tile is None:
                n_fail += 1
            else:
                lon, lat, coarse = res_tile
                c0 = int(round((lon - west) / res))
                r0 = int(round((north - (lat + 3)) / res))
                h = min(tile_cpx, coarse.shape[0], H - r0)
                w = min(tile_cpx, coarse.shape[1], W - c0)
                if h > 0 and w > 0 and r0 >= 0 and c0 >= 0:
                    ds.write(coarse[:h, :w], 1, window=Window(c0, r0, w, h))
                    donef.write(os.path.basename(futs[fut]) + "\n"); donef.flush()
                    n_ok += 1
            done_n = i + 1
            if done_n % 5 == 0 or done_n == len(todo):
                el = time.time() - t0
                rate = done_n / el if el > 0 else 0.0            # tiles/s
                eta = (len(todo) - done_n) / rate if rate > 0 else 0.0
                print(f"[worldcover] {done_n}/{len(todo)} tiles  "
                      f"({n_ok} written, {n_fail} failed)  "
                      f"{rate * 60:.1f} tiles/min  elapsed {el / 60:.1f} min  "
                      f"ETA {eta / 60:.0f} min", flush=True)
    _write_legend(args.out_dir, "worldcover", WORLDCOVER_LEGEND,
                  {"source": "ESA WorldCover v200 2021", "res_m": args.wc_res})
    print(f"[worldcover] done: {n_ok} tiles written, {n_fail} failed "
          f"({(time.time() - t0) / 60:.1f} min) -> {out}", flush=True)
    return out


# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["koppen", "soil", "worldcover", "all"],
                   default="all")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--bbox", type=float, nargs=4,
                   metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"),
                   default=[-180.0, -90.0, 180.0, 90.0],
                   help="restrict soil / WorldCover to a region (default: global)")
    p.add_argument("--overwrite", action="store_true")

    p.add_argument("--koppen_zip", help="Köppen-Geiger GeoTIFF zip (Beck et al. 2023)")
    p.add_argument("--koppen_period", default="1991_2020")

    p.add_argument("--soil_res", type=float, default=1000.0, help="metres")
    p.add_argument("--tile_px", type=int, default=2000, help="WMS request size")

    p.add_argument("--wc_res", type=float, default=100.0, help="metres")
    p.add_argument("--workers", type=int, default=2, help="parallel WorldCover downloads (each ~0.3 GB RAM)")
    p.add_argument("--chunk_rows", type=int, default=256, help="output rows per read; bounds RAM")
    p.add_argument("--tmp_dir", help="where WorldCover tiles are staged (default: system temp)")
    args = p.parse_args()
    if args.source in ("koppen", "all") and not args.koppen_zip:
        p.error("--koppen_zip is required for the Köppen raster")
    args.bbox = tuple(args.bbox)
    return args


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    if args.source in ("koppen", "all"):
        do_koppen(args)
    if args.source in ("soil", "all"):
        do_soil(args)
    if args.source in ("worldcover", "all"):
        do_worldcover(args)
    print("\nAll requested rasters ready in", args.out_dir)


if __name__ == "__main__":
    main()
