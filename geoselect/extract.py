"""Patch-token statistics of a frozen UniverSat encoder (paper Sec. 3.1).

    python -m geoselect.extract --sensor s2 --images CORE_S2L2A_SHARDS --norm NORM_DIR --out STATS_DIR \
        [--keep land_pool.parquet]

Every observation is encoded whole at 20 m (534 x 534 px, 240 m patches, 44 x 44 tokens). One
parquet per input shard holds, per observation:

  embedding        mean of the tokens (the global embedding f_i of Eq. 1)
  emb_std          per-feature standard deviation of the tokens (sigma_i of Eq. 2), fp16
  nodata_frac      share of missing 10 m pixels
  cloud_thick, cloud_thin, cloud_shadow   shares of the Major-TOM cloud-mask classes (S2 only)
  grid_cell, timestamp, product_id

  s2  10 bands (B02-B08, B8A, B11, B12); the 10 m bands are averaged 2 x 2, the 20 m bands are
      used as they are; z-scored with NORM_s2l2a.json
  s1  vv and vh averaged 2 x 2 in linear power, converted to dB, plus their ratio; z-scored with
      NORM_s1.json (python src/compute_norm.py)

--keep restricts the pass to the grid cells of a parquet (e.g. the land pool of
python -m geoselect.pool). Shards already written are skipped, so an interrupted run resumes.
Split the shards across GPUs with --rank / --world_size (the rank variables of srun and torchrun
are picked up). Then: python -m geoselect.local_diversity --stats STATS_DIR --out L.parquet
"""
import argparse
import io
import json
import os
import time
import warnings
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .embeddings import list_parquets

TIMESTAMP_COLUMNS = ["timestamp", "product_datetime", "sensing_time"]
S2_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]   # UniverSat's s2 order
S2_10M = ["B02", "B03", "B04", "B08"]
S2_20M = ["B05", "B06", "B07", "B8A", "B11", "B12"]
CLOUD_COLUMN = "cloud_mask"                       # 0 clear, 1 thick, 2 thin, 3 shadow
TILE_PX = 1068                                    # Major-TOM tile side at 10 m
UNIVERSAT = "gastruc/UniverSat"


def _norm(norm_dir, name, channels):
    with open(os.path.join(norm_dir, name)) as f:
        d = json.load(f)
    idx = [list(d["bands"]).index(c) for c in channels]
    mean = torch.tensor([float(d["mean"][i]) for i in idx]).view(1, -1, 1, 1)
    std = torch.tensor([float(d["std"][i]) for i in idx]).view(1, -1, 1, 1)
    return mean, std, d


class S2:
    name, bands = "s2", S2_10M + S2_20M

    def __init__(self, norm_dir):
        self.mean, self.std, _ = _norm(norm_dir, "NORM_s2l2a.json", S2_BANDS)
        self.order = [self.bands.index(b) for b in S2_BANDS]

    @staticmethod
    def decode(raw):
        from PIL import Image
        with io.BytesIO(raw) as buf:
            return np.asarray(Image.open(buf)).astype(np.float32)

    def preprocess(self, hi, lo):
        """(B, 4, 1068, 1068) + (B, 6, 534, 534) raw counts -> z-scored 20 m input, nodata share."""
        nodata = (hi == 0).all(dim=1).flatten(1).float().mean(1)
        x = torch.cat([F.avg_pool2d(hi, 2), lo], dim=1)[:, self.order]
        return (x - self.mean.to(x.device)) / self.std.to(x.device).clamp_min(1e-6), nodata


class S1:
    name = "s1"

    def __init__(self, norm_dir):
        from src.data.MajorTOM import MajorTOMS1Dataset as ds
        self.ds, self.bands, self.units = ds, list(ds.DEFAULT_BANDS), "db"
        channels = self.bands + list(ds.EXTRA_CHANNELS)
        self.mean, self.std, d = _norm(norm_dir, ds.NORM_FILENAME, channels)
        if str(d.get("units", "")).lower() != self.units:
            raise SystemExit(f"{ds.NORM_FILENAME} holds {d.get('units')!r} statistics, expected dB")

    @staticmethod
    def decode(raw):
        import rasterio
        from rasterio.errors import NotGeoreferencedWarning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NotGeoreferencedWarning)
            with rasterio.io.MemoryFile(raw) as mf, mf.open() as ds:
                return ds.read(1).astype(np.float32)

    def preprocess(self, hi, lo):
        """(B, 2, 1068, 1068) linear vv, vh -> z-scored 20 m input (dB + ratio), nodata share."""
        from src.data.MajorTOM import s1_convert_units, s1_ratio_channel
        nodata = (~torch.isfinite(hi) | (hi <= 0)).any(1).flatten(1).float().mean(1)
        x = F.avg_pool2d(hi, 2)
        vv, vh = s1_convert_units([x[:, 0], x[:, 1]], self.ds.SOURCE_UNITS, self.units)
        x = torch.stack([vv, vh, s1_ratio_channel(vv, vh, self.units)], 1)
        x = (x - self.mean.to(x.device)) / self.std.to(x.device).clamp_min(1e-6)
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), nodata


class Tiles(Dataset):
    """Raw bands of every (kept) row, in shard order. Rows outside --keep or undecodable come back flagged."""

    def __init__(self, shards, sensor, keep=None):
        self.shards, self.sensor, self.keep = shards, sensor, keep
        names = set(pq.ParquetFile(shards[0]).schema_arrow.names)
        self.ts = next(c for c in TIMESTAMP_COLUMNS if c in names)
        self.cloud = sensor.name == "s2" and CLOUD_COLUMN in names
        self.cols = sensor.bands + ["grid_cell", self.ts, "product_id"] + ([CLOUD_COLUMN] if self.cloud else [])
        self.index = [(si, r) for si, s in enumerate(shards) for r in range(pq.ParquetFile(s).metadata.num_rows)]
        self._files = OrderedDict()

    def __len__(self):
        return len(self.index)

    def __getstate__(self):
        return {**self.__dict__, "_files": OrderedDict()}

    def _read(self, si, row, cols):
        if si not in self._files:
            pf = pq.ParquetFile(self.shards[si])
            starts = np.cumsum([0] + [pf.metadata.row_group(g).num_rows for g in range(pf.metadata.num_row_groups)])
            self._files[si] = (pf, starts[:-1].tolist())
            if len(self._files) > 4:
                self._files.popitem(last=False)
        pf, starts = self._files[si]
        g = bisect_right(starts, row) - 1
        return pf.read_row_group(g, columns=cols).slice(row - starts[g], 1)

    def __getitem__(self, i):
        si, row = self.index[i]
        n_hi = 4 if self.sensor.name == "s2" else 2
        hi = np.zeros((n_hi, TILE_PX, TILE_PX), np.float32)
        lo = np.zeros((6 if self.sensor.name == "s2" else 0, TILE_PX // 2, TILE_PX // 2), np.float32)
        cloud = np.full(3, np.nan, np.float32)
        if self.keep is not None and self._read(si, row, ["grid_cell"])["grid_cell"][0].as_py() not in self.keep:
            return hi, lo, cloud, None, si, False
        t = self._read(si, row, self.cols)
        keys = {"grid_cell": t["grid_cell"][0].as_py(), "timestamp": str(t[self.ts][0].as_py()),
                "product_id": t["product_id"][0].as_py()}
        try:
            for j, b in enumerate(self.sensor.bands):
                a = self.sensor.decode(t[b][0].as_py())
                dst = hi[j] if j < n_hi else lo[j - n_hi]
                if a.shape != dst.shape:
                    a = F.interpolate(torch.from_numpy(a)[None, None], size=dst.shape, mode="bilinear",
                                      align_corners=False)[0, 0].numpy()
                dst[:] = a
            if self.cloud:
                m = np.asarray(self.sensor.decode(t[CLOUD_COLUMN][0].as_py()), dtype=np.int64)
                cloud[:] = np.bincount(m.ravel(), minlength=4)[1:4] / max(m.size, 1)
        except Exception:
            return hi, lo, cloud, keys, si, False
        return hi, lo, cloud, keys, si, True


def _collate(batch):
    return (torch.from_numpy(np.stack([b[0] for b in batch])), torch.from_numpy(np.stack([b[1] for b in batch])),
            np.stack([b[2] for b in batch]), [b[3] for b in batch], [b[4] for b in batch], [b[5] for b in batch])


def write_shard(path, rows, meta):
    """One statistics parquet, published atomically."""
    cols = {k: pa.array([r[k] for r in rows]) for k in ("grid_cell", "timestamp", "product_id")}
    emb = np.stack([r["embedding"] for r in rows]) if rows else np.zeros((0, 0), np.float32)
    d = emb.shape[1] if rows else 0
    cols["embedding"] = pa.ListArray.from_arrays(pa.array(np.arange(0, (len(rows) + 1) * d, d, dtype=np.int32)),
                                                 pa.array(emb.reshape(-1).astype(np.float32)))
    std = np.stack([r["emb_std"] for r in rows]).astype("<f2") if rows else np.zeros((0, 0), "<f2")
    cols["emb_std"] = pa.array([s.tobytes() for s in std], type=pa.binary(2 * d) if rows else pa.binary())
    for k in ("nodata_frac", "cloud_thick", "cloud_thin", "cloud_shadow"):
        cols[k] = pa.array([r[k] for r in rows], type=pa.float32())
    table = pa.table(cols).replace_schema_metadata({"geoselect": json.dumps(meta)})
    pq.write_table(table, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def read_stats(path, columns=None):
    """A statistics parquet as numpy arrays (emb_std decoded to (N, D) fp16)."""
    t = pq.read_table(path, columns=columns)
    out = {}
    for name in t.column_names:
        col = t[name].combine_chunks()
        if name == "emb_std":
            out[name] = np.frombuffer(b"".join(col.to_pylist()), dtype="<f2").reshape(len(col), -1)
        elif name == "embedding":
            out[name] = np.asarray(col.values.to_numpy(zero_copy_only=False), np.float32).reshape(len(col), -1)
        else:
            out[name] = col.to_numpy(zero_copy_only=False)
    return out


def load_universat(local_dir, device):
    if local_dir:
        model = torch.hub.load(local_dir, "universat", source="local", pretrained=True)
    else:
        model = torch.hub.load(UNIVERSAT, "universat", pretrained=True)
    return model.eval().to(device)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sensor", choices=["s2", "s1"], required=True)
    p.add_argument("--images", required=True, help="Major-TOM image shards (Core-S2L2A or Core-S1RTC)")
    p.add_argument("--norm", required=True, help="directory holding NORM_s2l2a.json / NORM_s1.json")
    p.add_argument("--out", required=True, help="output directory for the statistics shards")
    p.add_argument("--keep", help="parquet with a grid_cell column: only these cells are encoded")
    p.add_argument("--universat", help="local UniverSat clone (default: torch hub, gastruc/UniverSat)")
    p.add_argument("--input_res", type=float, default=20.0, help="metres per input pixel")
    p.add_argument("--patch_size", type=float, default=240.0, help="metres per token")
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--rank", type=int, default=int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", 0))))
    p.add_argument("--world_size", type=int,
                   default=int(os.environ.get("SLURM_NTASKS", os.environ.get("WORLD_SIZE", 1))))
    p.add_argument("--device")
    args = p.parse_args()
    if args.input_res != 20.0:
        p.error("the 2 x 2 averaging assumes --input_res 20")

    if not args.device:
        local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
        args.device = f"cuda:{local % torch.cuda.device_count()}" if torch.cuda.is_available() else "cpu"
    sensor = S2(args.norm) if args.sensor == "s2" else S1(args.norm)
    keep = None
    if args.keep:
        keep = set(pq.read_table(args.keep, columns=["grid_cell"]).column("grid_cell").to_pylist())
    shards = [s for s in list_parquets(args.images)
              if set(sensor.bands) <= set(pq.ParquetFile(s).schema_arrow.names)][args.rank::args.world_size]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [s for s in shards if not (out / f"{Path(s).stem}.parquet").exists()]
    print(f"[rank {args.rank}/{args.world_size}] {len(shards)} shards, {len(todo)} to process on {args.device}")
    if not todo:
        return

    model = load_universat(args.universat, args.device)
    amp = args.device.startswith("cuda")
    meta = {"sensor": args.sensor, "input_res": args.input_res, "patch_size": args.patch_size}
    loader = DataLoader(Tiles(todo, sensor, keep), batch_size=args.batch_size, num_workers=args.num_workers,
                        collate_fn=_collate, pin_memory=amp, persistent_workers=args.num_workers > 0,
                        prefetch_factor=4 if args.num_workers > 0 else None)
    current, rows, skipped, t0 = None, [], 0, time.time()

    def flush(si):
        write_shard(out / f"{Path(todo[si]).stem}.parquet", rows, meta)
        print(f"[rank {args.rank}] {Path(todo[si]).stem}: {len(rows):,} tiles ({time.time() - t0:.0f}s)", flush=True)
        rows.clear()

    with torch.inference_mode():
        for hi, lo, cloud, keys, sidx, ok in loader:
            todo_b = [b for b in range(len(ok)) if ok[b]]
            if todo_b:
                x, nodata = sensor.preprocess(hi[todo_b].to(args.device, non_blocking=True),
                                              lo[todo_b].to(args.device, non_blocking=True))
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                    tokens, _ = model.encode({args.sensor: x}, patch_size=args.patch_size,
                                             input_res={args.sensor: args.input_res})
                t = tokens.float()
                mu = t.mean(1)
                std = (t - mu[:, None]).square().mean(1).sqrt()
                mu, std, nodata = mu.cpu().numpy(), std.cpu().numpy(), nodata.cpu().numpy()
            j = 0
            for b, si in enumerate(sidx):
                if current is not None and si != current:
                    flush(current)
                current = si
                if not ok[b]:
                    skipped += keys[b] is not None
                    continue
                if np.isfinite(mu[j]).all():
                    rows.append({**keys[b], "embedding": mu[j], "emb_std": std[j], "nodata_frac": nodata[j],
                                 "cloud_thick": cloud[b, 0], "cloud_thin": cloud[b, 1], "cloud_shadow": cloud[b, 2]})
                else:
                    skipped += 1
                j += 1
    if current is not None:
        flush(current)
    print(f"[rank {args.rank}] done, {skipped} undecodable tiles skipped, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
