"""Training index of S2-NAIP (one sample = one tile x date), read by src/data/S2NAIPReady.py.

    python -m s2naip.index --root $S2NAIP --out $S2NAIP/train_index/full
    python -m s2naip.index --root $S2NAIP --out $S2NAIP/train_index/geoselect_1pct \\
        --keep-list keeplists/s2naip/geoselect_1pct.parquet --norm keeplists/s2naip/norm.json

Writes into --out:
    tars.txt    one ready file per line, relative to <root>/ready (line number = tar_id)
    train.npy   int32, tar_id << 16 | ready_row, shuffled once (--seed)
    val.npy     same packing, sorted: every image of the validation tiles
    norm.json   per-band mean / std of the training images, bands in S2NAIP_BANDS order
    meta.json   filters, counts, seed

Pool: one image per datatake, decoded, cloud_frac <= --max-cloud and nodata_frac <= --max-nodata
(302M images with the defaults). Validation holds out every date of the tiles whose key hashes into
1 / --val-mod: the split is by tile and fixed, so a keep-list index has the same validation set as the
full index and keep-lists drawn from the training pool never reach it. With --keep-list, training is
restricted to the listed images; pass the full index's norm.json with --norm so every run shares the
input normalisation (the paper's S2-NAIP runs all use keeplists/s2naip/norm.json).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq

from .common import HI_LEN, HI_SLOTS, LO_LEN, LO_SLOTS, REC_LEN, ROW_BITS, S2NAIP_BANDS, is_val_tile, kept_mask, \
    log, quality_files


def _one(job):
    tar_id, qpath, max_cloud, max_nodata, val_mod, keep = job
    t = pq.read_table(qpath, columns=["projection", "col", "row", "index", "cloud_frac", "nodata_frac", "ready_row"])
    m = kept_mask(t, max_cloud, max_nodata)
    proj, col, row = (t[c].to_numpy() for c in ("projection", "col", "row"))
    val = is_val_tile(proj, col, row, val_mod)
    tr = m & ~val
    if keep is not None:
        key = (col.astype(np.int64) << 32) ^ ((row.astype(np.int64) & 0xFFFFFF) << 8) ^ t["index"].to_numpy()
        tr &= np.isin(key, keep)
    packed = (np.int64(tar_id) << ROW_BITS) | t["ready_row"].to_numpy().astype(np.int64)
    return tar_id, packed[tr].astype(np.int32), packed[m & val].astype(np.int32), int(len(t))


def read_records(root: str, tars: list, packed: np.ndarray) -> np.ndarray:
    """(n, REC_LEN) uint16 records for packed indices (sorted reads, one open per tar)."""
    order = np.argsort(packed, kind="stable")
    out = np.empty((len(packed), REC_LEN), np.uint16)
    cur, fd = -1, None
    for i in order:
        tid, r = int(packed[i]) >> ROW_BITS, int(packed[i]) & 0xFFFF
        if tid != cur:
            if fd is not None:
                os.close(fd)
            fd, cur = os.open(os.path.join(root, "ready", tars[tid]), os.O_RDONLY), tid
        out[i] = np.frombuffer(os.pread(fd, REC_LEN * 2, r * REC_LEN * 2), dtype="<u2")
    if fd is not None:
        os.close(fd)
    return out


def _norm_part(job):
    root, tars, packed = job
    rec = read_records(root, tars, packed).astype(np.float64)
    hi = rec[:, :HI_LEN].reshape(-1, 4, 64 * 64)
    lo = rec[:, HI_LEN:HI_LEN + LO_LEN].reshape(-1, 6, 32 * 32)
    s, ss, n = np.zeros(10), np.zeros(10), np.zeros(10)
    s[HI_SLOTS], ss[HI_SLOTS], n[HI_SLOTS] = hi.sum((0, 2)), (hi ** 2).sum((0, 2)), hi.shape[0] * hi.shape[2]
    s[LO_SLOTS], ss[LO_SLOTS], n[LO_SLOTS] = lo.sum((0, 2)), (lo ** 2).sum((0, 2)), lo.shape[0] * lo.shape[2]
    return s, ss, n


def load_keep_list(path: str) -> tuple[dict, int]:
    """Keep-list parquet(s) of projection, col, row, index -> ({tar stem: sorted int64 keys}, rows)."""
    files = sorted(glob.glob(os.path.join(path, "**", "*.parquet"), recursive=True)) if os.path.isdir(path) \
        else [path]
    out, n = {}, 0
    for f in files:
        t = pq.read_table(f, columns=["projection", "col", "row", "index"])
        n += len(t)
        proj, col, row, idx = (t[c].to_numpy().astype(np.int64) for c in ("projection", "col", "row", "index"))
        key = (col << 32) ^ ((row & 0xFFFFFF) << 8) ^ idx
        tcode = np.stack([proj, np.floor_divide(col, 32), np.floor_divide(row, 32)], 1)   # rows grouped by tar
        uniq, inv = np.unique(tcode, axis=0, return_inverse=True)
        inv = np.asarray(inv).reshape(-1)
        order = np.argsort(inv, kind="stable")
        bounds = np.searchsorted(inv[order], np.arange(len(uniq) + 1))
        for u in range(len(uniq)):
            s = f"{int(uniq[u, 0])}_{int(uniq[u, 1])}_{int(uniq[u, 2])}"
            out.setdefault(s, []).append(key[order[bounds[u]:bounds[u + 1]]])
    return {k: np.sort(np.concatenate(v)) for k, v in out.items()}, n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="S2-NAIP root with quality/ and ready/ (s2naip.clean)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-cloud", type=float, default=0.05)
    ap.add_argument("--max-nodata", type=float, default=0.0)
    ap.add_argument("--val-mod", type=int, default=1000, help="1 / val_mod of the tiles go to validation")
    ap.add_argument("--keep-list", default=None, help="parquet (or dir) of projection, col, row, index")
    ap.add_argument("--norm", default=None, help="norm.json to use instead of computing one")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--norm-samples", type=int, default=200_000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    args = ap.parse_args()
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    qfiles = quality_files(args.root)
    tars = [os.path.join(os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-8] + ".u16") for f in qfiles]
    assert len(tars) < 2 ** 15, "tar_id must fit the int32 packing"
    keep, n_keep = load_keep_list(args.keep_list) if args.keep_list else (None, 0)
    if keep is not None:
        log(f"keep-list: {n_keep:,} images in {len(keep)} tars")
    jobs = [(i, q, args.max_cloud, args.max_nodata, args.val_mod,
             (keep.get(os.path.basename(q)[:-8], np.empty(0, np.int64)) if keep is not None else None))
            for i, q in enumerate(qfiles)]
    train, val = [None] * len(jobs), [None] * len(jobs)
    n_all = 0
    with Pool(args.workers) as p:
        for tid, tr, va, n in p.imap_unordered(_one, jobs, chunksize=16):
            train[tid], val[tid] = tr, va
            n_all += n
    train = np.concatenate(train)
    val = np.sort(np.concatenate(val))
    log(f"{n_all:,} images in the quality tables -> train {len(train):,}, val {len(val):,} ({len(qfiles)} tars)")
    if keep is not None and len(train) != n_keep:
        sys.exit(f"{n_keep - len(train):,} keep-list images are not in the training pool (other filters, or "
                 f"validation tiles)")
    np.random.default_rng(args.seed).shuffle(train)
    np.save(os.path.join(args.out, "train.npy"), train)
    np.save(os.path.join(args.out, "val.npy"), val)
    with open(os.path.join(args.out, "tars.txt"), "w") as f:
        f.write("\n".join(tars) + "\n")

    if args.norm:
        shutil.copyfile(args.norm, os.path.join(args.out, "norm.json"))
    else:   # on the first norm_samples of the shuffled training index, i.e. a uniform sample
        sample = train[: args.norm_samples]
        parts = np.array_split(sample, args.workers * 4)
        S, SS, N = np.zeros(10), np.zeros(10), np.zeros(10)
        with Pool(args.workers) as p:
            for s, ss, n in p.imap_unordered(_norm_part, [(args.root, tars, x) for x in parts]):
                S, SS, N = S + s, SS + ss, N + n
        mean = S / N
        std = np.sqrt(np.maximum(SS / N - mean ** 2, 1e-12))
        with open(os.path.join(args.out, "norm.json"), "w") as f:
            json.dump({"mean": mean.tolist(), "std": std.tolist(), "bands": S2NAIP_BANDS}, f, indent=1)
    meta = dict(max_cloud=args.max_cloud, max_nodata=args.max_nodata, val_mod=args.val_mod,
                keep_list=args.keep_list, seed=args.seed, n_train=int(len(train)), n_val=int(len(val)),
                n_quality=int(n_all), bands=S2NAIP_BANDS, packing=f"tar_id << {ROW_BITS} | ready_row",
                norm=args.norm or f"first {args.norm_samples} training images")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    log(f"done  [{time.time() - t0:.0f}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
