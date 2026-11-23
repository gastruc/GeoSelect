"""Clean the S2-NAIP Sentinel-2 images: one quality table and one GPU-ready record file per tar.

    python -m s2naip.clean meta   --root $S2NAIP
    python -m s2naip.clean pixels --root $S2NAIP [--task-id i --num-tasks n]
    python -m s2naip.clean summary --root $S2NAIP

``meta``    sentinel2.csv -> <root>/quality_meta/sentinel2_<zone>/<tar>.parquet, one row per image,
            sorted (col, row, index). Flags:
              * dup_keep: a quarter of the images repeat a datatake (same satellite and sensing time)
                already in the tile, mostly the same scene processed twice. One per (tile, datatake)
                is kept: newest processing baseline, then newest generation time, then lowest index.
              * offset: 1000 for processing baseline >= 04.00, whose L1C values are
                10000 x reflectance + 1000. It is subtracted from the pixels.
``pixels``  per tar: decode the three GeoTIFFs of every tile, compute the cloud fraction of each kept
            image with the s2cloudless LightGBM model on the 16x16 grid at 40 m (probability > 0.4),
            the share of missing pixels, and write the GPU-ready records of the kept images:
                <root>/quality/sentinel2_<zone>/<tar>.parquet   (meta columns + nodata_frac,
                    cloud_frac, ..., ready_row = row of the image in the .u16, -1 if not written)
                <root>/ready/sentinel2_<zone>/<tar>.u16         (n, 22528) uint16 per image:
                    B02, B03, B04, B08 @ 64x64 | B05, B06, B07, B8A, B11, B12 @ 32x32, offset removed
            Tasks take tars[task_id::num_tasks]; finished tars are skipped, so the step resumes.
``summary`` counts and cloud statistics over the quality tables.

The 20 m GeoTIFF of S2-NAIP stores B05, B06, B07, B11, B12, B8A (its README says B8A, B11, B12 last);
the records are written in the physical order above.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import os
import re
import sys
import tarfile
import time
import traceback
from multiprocessing import Pool

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

from .common import HI_LEN, LO_LEN, TAR_SIDE, log

CLOUD_THR = 0.4        # s2cloudless default
CIRRUS_THR = 0.012
OFFSET_FROM = 400      # baseline N0400 introduced RADIO_ADD_OFFSET = -1000

# channel positions inside each tif
I8 = {"B02": 0, "B03": 1, "B04": 2, "B08": 3}
I16 = {"B05": 0, "B06": 1, "B07": 2, "B11": 3, "B12": 4, "B8A": 5}
I32 = {"B01": 0, "B09": 1, "B10": 2}
S2CL_BANDS = ["B01", "B02", "B04", "B05", "B08", "B8A", "B09", "B10", "B11", "B12"]   # s2cloudless input order
LO_ORDER = [I16[b] for b in ("B05", "B06", "B07", "B8A", "B11", "B12")]


def default_model() -> str:
    """The LightGBM model file shipped with the s2cloudless package (not imported: it needs sentinelhub)."""
    spec = importlib.util.find_spec("s2cloudless")
    if spec is None or not spec.submodule_search_locations:
        return ""
    return os.path.join(list(spec.submodule_search_locations)[0], "models",
                        "pixel_s2_cloud_detector_lightGBM_v0.1.txt")


# ---------------------------------------------------------------------------------- meta
def stage_meta(args) -> int:
    csv = os.path.join(args.root, "sentinel2.csv")
    out = os.path.join(args.root, "quality_meta")
    tmp = os.path.join(out, "_by_zone")
    os.makedirs(tmp, exist_ok=True)
    done_flag = os.path.join(out, "DONE")
    if os.path.exists(done_flag) and not args.overwrite:
        log(f"{done_flag} exists, nothing to do")
        return 0

    # 1) stream the CSV once, split by zone (the CSV is not sorted by tile)
    zone_files = sorted(glob.glob(os.path.join(tmp, "*.parquet")))
    if not os.path.exists(os.path.join(tmp, "SPLIT_DONE")) or args.overwrite:
        for f in zone_files:
            os.remove(f)
        types = {"projection": pa.int32(), "col": pa.int32(), "row": pa.int32(),
                 "index": pa.int16(), "scene": pa.string()}
        reader = pacsv.open_csv(csv, read_options=pacsv.ReadOptions(block_size=1 << 28),
                                convert_options=pacsv.ConvertOptions(column_types=types))
        writers, n, t0 = {}, 0, time.time()
        for batch in reader:
            tb = pa.Table.from_batches([batch])
            proj = tb["projection"].to_numpy()
            for z in np.unique(proj):
                part = tb.filter(pc.equal(tb["projection"], pa.scalar(int(z), pa.int32())))
                if z not in writers:
                    writers[z] = pq.ParquetWriter(os.path.join(tmp, f"{z}.parquet"), part.schema)
                writers[z].write_table(part)
            n += len(tb)
        for w in writers.values():
            w.close()
        open(os.path.join(tmp, "SPLIT_DONE"), "w").write(f"{n}\n")
        log(f"csv split into {len(writers)} zones: {n:,} rows in {time.time() - t0:.0f}s")
        zone_files = sorted(glob.glob(os.path.join(tmp, "*.parquet")))

    # 2) per zone: parse the scene ids, flag duplicates, write one parquet per tar (~15 GB RAM per zone)
    tot = dict(rows=0, dup=0, off=0, tars=0, tars_nofile=0, files_nocsv=0)
    with Pool(min(args.meta_procs, len(zone_files))) as pool:
        for st in pool.imap_unordered(_meta_zone, [(zf, args.root, out) for zf in zone_files]):
            for k in tot:
                tot[k] += st[k]
    log(f"{tot['rows']:,} images in {tot['tars']} tars; duplicates {tot['dup'] / tot['rows']:.2%} "
        f"-> {tot['rows'] - tot['dup']:,} kept; offset {tot['off'] / tot['rows']:.2%}; "
        f"tars without file {tot['tars_nofile']}, files without csv rows {tot['files_nocsv']}")
    open(done_flag, "w").write(f"{tot}\n")
    return 0


def _meta_zone(job) -> dict:
    zf, root, out = job
    zone = int(os.path.basename(zf).split(".")[0])
    t0 = time.time()
    tb = pq.read_table(zf)
    scene = pc.replace_substring(tb["scene"], ".SAFE", "")   # ~0.5% of the ids carry it
    lens = pc.utf8_length(scene)
    if pc.min(lens).as_py() != 60 or pc.max(lens).as_py() != 60 or not pc.all(
            pc.equal(pc.utf8_slice_codeunits(scene, 26, 28), "_N")).as_py():
        raise ValueError(f"zone {zone}: unexpected scene id layout, e.g. {scene[0]}")
    # S2B_MSIL1C_20200522T185919_N0209_R013_T10TCK_20200522T223029
    sat = pc.utf8_slice_codeunits(scene, 2, 3)                                     # A/B/C/D
    sat_i = pc.fill_null(pc.index_in(sat, value_set=pa.array(list("ABCD"))), 9)
    sat_i = sat_i.to_numpy().astype(np.int64)
    sens = pc.cast(pc.replace_substring(pc.utf8_slice_codeunits(scene, 11, 26), "T", ""),
                   pa.int64()).to_numpy()
    bl = pc.cast(pc.utf8_slice_codeunits(scene, 28, 32), pa.int16()).to_numpy()
    gen = pc.cast(pc.replace_substring(pc.utf8_slice_codeunits(scene, 45, 60), "T", ""),
                  pa.int64()).to_numpy()
    col = tb["col"].to_numpy()
    row = tb["row"].to_numpy()
    idx = tb["index"].to_numpy()
    # dup_keep: first of each (col, row, satellite, sensing time) after newest baseline / generation
    o = np.lexsort((idx, -gen, -bl.astype(np.int64), sens, sat_i, row, col))
    k = np.stack([col[o], row[o], sat_i[o], sens[o]], 1)
    first = np.ones(len(o), bool)
    first[1:] = (k[1:] != k[:-1]).any(1)
    dup_keep = np.empty(len(o), bool)
    dup_keep[o] = first
    offset = np.where(bl >= OFFSET_FROM, 1000, 0).astype(np.int16)
    tc = np.floor_divide(col, TAR_SIDE)
    tr = np.floor_divide(row, TAR_SIDE)
    # Dictionary-encode the scene ids: take() on a > 2 GB string column overflows its int32 offsets.
    scene = pc.dictionary_encode(scene).unify_dictionaries().combine_chunks()
    full = pa.table({
        "projection": tb["projection"], "col": tb["col"], "row": tb["row"], "index": tb["index"],
        "scene": scene, "date": pa.array((sens // 1_000_000).astype(np.int32)),
        "baseline": pa.array(bl), "offset": pa.array(offset), "dup_keep": pa.array(dup_keep),
    })
    o2 = np.lexsort((idx, row, col, tr, tc))
    full = full.take(pa.array(o2))
    tc, tr = tc[o2], tr[o2]
    cut = np.flatnonzero((tc[1:] != tc[:-1]) | (tr[1:] != tr[:-1])) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(tc)]
    zdir = os.path.join(out, f"sentinel2_{zone}")
    os.makedirs(zdir, exist_ok=True)
    have = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(root, f"sentinel2_{zone}", "*.tar"))}
    stems = set()
    for s, e in zip(starts, ends):
        stem = f"{zone}_{int(tc[s])}_{int(tr[s])}"
        stems.add(stem)
        part = full.slice(s, e - s)
        part = part.set_column(part.schema.get_field_index("scene"), "scene", pc.cast(part["scene"], pa.string()))
        pq.write_table(part, os.path.join(zdir, stem + ".parquet"), compression="zstd")
    nofile = stems - have
    nocsv = have - stems
    log(f"zone {zone}: {len(full):,} images, {len(stems)} tars (no tar file: {len(nofile)}, tar without "
        f"csv rows: {len(nocsv)}), dup {(~dup_keep).mean():.1%}, offset {(offset > 0).mean():.1%}  "
        f"[{time.time() - t0:.0f}s]")
    return dict(rows=len(full), dup=int((~dup_keep).sum()), off=int((offset > 0).sum()),
                tars=len(stems), tars_nofile=len(nofile), files_nocsv=len(nocsv))


# -------------------------------------------------------------------------------- pixels
_BST = None


def _init_worker(model):
    global _BST
    os.environ["OMP_NUM_THREADS"] = "1"
    from lightgbm import Booster
    _BST = Booster(model_file=model)


def _decode(raw: bytes) -> np.ndarray:
    from rasterio.io import MemoryFile
    with MemoryFile(raw) as m, m.open() as ds:
        return ds.read()


def tile_quality(b8, b16, b32, offset, keep, bst):
    """b8 (T,4,64,64) b16 (T,6,32,32) b32 (T,3,16,16) uint16; offset (T,); keep (T,) bool."""
    T = b8.shape[0]
    res = {k: np.full(T, np.nan, np.float32) for k in
           ("nodata_frac", "b02_mean", "cloud_prob", "cloud_frac", "cirrus_frac", "snow_frac", "shadow_frac")}
    res["nodata_frac"][:] = (b8 == 0).all(1).mean((1, 2))
    off = offset.astype(np.float32)[:, None, None, None]
    # 40 m grid, TOA reflectance with the offset removed
    r8 = np.clip((b8.reshape(T, 4, 16, 4, 16, 4).mean((3, 5), dtype=np.float32) - off) / 1e4, 0, None)
    r16 = np.clip((b16.reshape(T, 6, 16, 2, 16, 2).mean((3, 5), dtype=np.float32) - off) / 1e4, 0, None)
    r32 = np.clip((b32.astype(np.float32) - off) / 1e4, 0, None)
    band = {**{k: r8[:, i] for k, i in I8.items()}, **{k: r16[:, i] for k, i in I16.items()},
            **{k: r32[:, i] for k, i in I32.items()}}
    res["b02_mean"][:] = band["B02"].mean((1, 2))
    if not keep.any():
        return res
    X = np.stack([band[b][keep] for b in S2CL_BANDS], -1)                 # (K,16,16,10)
    # Prediction early stop (|raw score| > 8, checked every 20 trees): 1.3x faster, no pixel flipped at p = 0.4.
    p = bst.predict(X.reshape(-1, 10), num_threads=1, pred_early_stop=True, pred_early_stop_freq=20,
                    pred_early_stop_margin=8.0).reshape(X.shape[:3]).astype(np.float32)
    cloud = p > CLOUD_THR
    res["cloud_prob"][keep] = p.mean((1, 2))
    res["cloud_frac"][keep] = cloud.mean((1, 2))
    res["cirrus_frac"][keep] = (band["B10"][keep] > CIRRUS_THR).mean((1, 2))
    b03, b08, b11 = band["B03"][keep], band["B08"][keep], band["B11"][keep]
    ndsi = (b03 - b11) / np.maximum(b03 + b11, 1e-4)
    res["snow_frac"][keep] = ((ndsi > 0.4) & (b08 > 0.11) & (b03 > 0.1)).mean((1, 2))
    clear = cloud.mean((1, 2)) < 0.05
    if clear.sum() >= 3:
        m08 = np.median(b08[clear], 0)
        m11 = np.median(b11[clear], 0)
        sh = (b08 < 0.65 * m08) & (b11 < 0.65 * m11) & ~cloud & (m08 > 0.1)
        res["shadow_frac"][keep] = sh.mean((1, 2))
    return res


def process_tar(job):
    tar_path, meta_path, out_path, ready_path = job
    t0 = time.time()
    rf = None
    try:
        meta = pq.read_table(meta_path)
        n = len(meta)
        col = meta["col"].to_numpy()
        row = meta["row"].to_numpy()
        idx = meta["index"].to_numpy().astype(np.int64)
        offset = meta["offset"].to_numpy()
        keep = meta["dup_keep"].to_numpy(zero_copy_only=False)
        status = np.ones(n, np.int8)                     # 0 ok, 1 tile not in the tar, 2 channel count, 3 decode
        ready_row = np.full(n, -1, np.int32)
        n_ready = 0
        os.makedirs(os.path.dirname(ready_path), exist_ok=True)
        ready_tmp = ready_path + f".tmp{os.getpid()}"
        rf = open(ready_tmp, "wb", buffering=16 << 20)
        cols = {k: np.full(n, np.nan, np.float32) for k in
                ("nodata_frac", "b02_mean", "cloud_prob", "cloud_frac", "cirrus_frac", "snow_frac", "shadow_frac")}
        cut = np.flatnonzero((col[1:] != col[:-1]) | (row[1:] != row[:-1])) + 1
        starts, ends = np.r_[0, cut], np.r_[cut, n]
        rows_of = {(int(col[s]), int(row[s])): (s, e) for s, e in zip(starts, ends)}
        pat = re.compile(r"(-?\d+)_(-?\d+)_(-?\d+)_(8|16|32)\.tif$")
        buf, n_tiles, n_img, extra = {}, 0, 0, 0
        with tarfile.open(tar_path, "r|") as tf:
            for m in tf:
                mm = pat.search(m.name)
                if not mm:
                    continue
                key = (int(mm.group(2)), int(mm.group(3)))
                if key not in rows_of:
                    extra += 1
                    continue
                buf.setdefault(key, {})[mm.group(4)] = tf.extractfile(m).read()
                if len(buf[key]) < 3:
                    continue
                raw = buf.pop(key)
                s, e = rows_of[key]
                T = e - s
                try:
                    a8, a16, a32 = _decode(raw["8"]), _decode(raw["16"]), _decode(raw["32"])
                except Exception:
                    status[s:e] = 3
                    continue
                if a8.shape[0] != 4 * T or a16.shape[0] != 6 * T or a32.shape[0] != 3 * T or \
                        not np.array_equal(idx[s:e], np.arange(T)):
                    status[s:e] = 2
                    continue
                r = tile_quality(a8.reshape(T, 4, 64, 64), a16.reshape(T, 6, 32, 32),
                                 a32.reshape(T, 3, 16, 16), offset[s:e], keep[s:e], _BST)
                for k, v in r.items():
                    cols[k][s:e] = v
                status[s:e] = 0
                n_tiles += 1
                n_img += T
                kk = keep[s:e]
                if kk.any():                                                  # channels are date-major
                    K = int(kk.sum())
                    hi = a8.reshape(T, HI_LEN)[kk]
                    lo = a16.reshape(T, 6, 32 * 32)[kk][:, LO_ORDER].reshape(K, LO_LEN)
                    rec = np.concatenate([hi, lo], 1).astype(np.int32)
                    rec -= offset[s:e][kk].astype(np.int32)[:, None]
                    rf.write(np.clip(rec, 0, 65535).astype("<u2").tobytes())
                    ready_row[s:e][kk] = np.arange(n_ready, n_ready + K, dtype=np.int32)
                    n_ready += K
        tb = meta.append_column("status", pa.array(status))
        for k, v in cols.items():
            tb = tb.append_column(k, pa.array(v))
        tb = tb.append_column("ready_row", pa.array(ready_row))
        rf.close()                  # records first, then the table that points into them
        rf = None
        os.replace(ready_tmp, ready_path)
        tmp = out_path + f".tmp{os.getpid()}"
        pq.write_table(tb, tmp, compression="zstd")
        os.replace(tmp, out_path)
        return dict(tar=os.path.basename(tar_path), tiles=n_tiles, images=n_img, bad=int((status != 0).sum()),
                    extra_members=extra, ready=n_ready, sec=time.time() - t0, err=None)
    except Exception:
        if rf is not None:
            rf.close()
            try:
                os.remove(ready_tmp)
            except OSError:
                pass
        return dict(tar=os.path.basename(tar_path), err=traceback.format_exc(), sec=time.time() - t0)


def stage_pixels(args) -> int:
    meta_dir = os.path.join(args.root, "quality_meta")
    if not os.path.exists(os.path.join(meta_dir, "DONE")):
        log("run the meta stage first")
        return 1
    if not args.model or not os.path.exists(args.model):
        log("s2cloudless model not found: pip install s2cloudless, or pass --model")
        return 1
    metas = sorted(glob.glob(os.path.join(meta_dir, "sentinel2_*", "*.parquet")))
    if args.only:
        metas = [m for m in metas if re.search(args.only, m)]
    metas = metas[args.task_id::args.num_tasks]
    t0 = time.time()
    mine = {os.path.basename(m)[:-8] for m in metas}
    for sub in ("quality", "ready"):                     # partial files of an interrupted run
        for zd in glob.glob(os.path.join(args.root, sub, "sentinel2_*")):
            for f in os.listdir(zd):
                if ".tmp" in f and f.split(".")[0] in mine:
                    os.remove(os.path.join(zd, f))
    jobs = []
    for mp in metas:
        zdir = os.path.basename(os.path.dirname(mp))
        stem = os.path.basename(mp)[:-8]
        tar = os.path.join(args.root, zdir, stem + ".tar")
        out = os.path.join(args.root, "quality", zdir, stem + ".parquet")
        ready = os.path.join(args.root, "ready", zdir, stem + ".u16")
        if os.path.exists(out) and not args.overwrite:
            continue
        if not os.path.exists(tar):
            log(f"no tar for {stem}, skipped")
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        jobs.append((tar, mp, out, ready))
    log(f"task {args.task_id}/{args.num_tasks}: {len(metas)} tars, {len(jobs)} to do, {args.workers} workers")
    n_img, done, fails = 0, 0, []
    with Pool(args.workers, initializer=_init_worker, initargs=(args.model,)) as pool:
        for r in pool.imap_unordered(process_tar, jobs):
            done += 1
            if r["err"]:
                fails.append(r["tar"])
                log(f"FAILED {r['tar']}:\n{r['err']}")
                continue
            n_img += r["images"]
            if r["bad"] or r["extra_members"]:
                log(f"  {r['tar']}: {r['bad']} images not processed, {r['extra_members']} tar members without csv rows")
            if done % args.log_every == 0 or done == len(jobs):
                el = time.time() - t0
                log(f"  {done}/{len(jobs)} tars, {n_img:,} images, {n_img / el:.0f} img/s, "
                    f"ETA {(len(jobs) - done) * el / done / 60:.0f} min")
    log(f"task {args.task_id} done: {done} tars, {len(fails)} failed, {time.time() - t0:.0f}s")
    return 1 if fails else 0


# ------------------------------------------------------------------------------- summary
def stage_summary(args) -> int:
    files = sorted(glob.glob(os.path.join(args.root, "quality", "sentinel2_*", "*.parquet")))
    n_meta = len(glob.glob(os.path.join(args.root, "quality_meta", "sentinel2_*", "*.parquet")))
    log(f"{len(files)} / {n_meta} tars have a quality table")
    if not files:
        return 1
    thr = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0]
    acc = dict(n=0, keep=0, off=0, bad=0, clear_complete=0)
    surv = np.zeros(len(thr), np.int64)
    for f in files:
        t = pq.read_table(f, columns=["dup_keep", "offset", "status", "nodata_frac", "cloud_frac", "ready_row"])
        keep = t["dup_keep"].to_numpy(zero_copy_only=False)
        ok = t["status"].to_numpy() == 0
        cf = t["cloud_frac"].to_numpy()
        nd = t["nodata_frac"].to_numpy()
        m = keep & ok
        acc["n"] += len(t)
        acc["keep"] += int(keep.sum())
        acc["off"] += int((t["offset"].to_numpy() > 0).sum())
        acc["bad"] += int((~ok).sum())
        acc["clear_complete"] += int((m & (cf <= 0.05) & (nd <= 0)).sum())
        surv += [int((m & (cf <= x)).sum()) for x in thr]
    n = max(acc["n"], 1)
    log(f"images {acc['n']:,}; one per datatake {acc['keep']:,} ({acc['keep'] / n:.1%}); offset {acc['off'] / n:.1%}; "
        f"not decoded {acc['bad']:,}; cloud_frac <= 0.05 and no missing pixel: {acc['clear_complete']:,}")
    log("kept images with cloud_frac <= " + "  ".join(f"{t}: {x / 1e6:.1f}M" for t, x in zip(thr, surv)))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["meta", "pixels", "summary"])
    ap.add_argument("--root", required=True, help="the downloaded S2-NAIP (sentinel2.csv, sentinel2_<zone>/*.tar)")
    ap.add_argument("--model", default=default_model(), help="s2cloudless LightGBM model file")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--num-tasks", type=int, default=1)
    ap.add_argument("--only", default=None, help="regex on the tar path (tests)")
    ap.add_argument("--meta-procs", type=int, default=4, help="zones processed at once (meta)")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    return {"meta": stage_meta, "pixels": stage_pixels, "summary": stage_summary}[args.stage](args)


if __name__ == "__main__":
    sys.exit(main())
