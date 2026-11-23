"""Major-TOM Core datasets for pretraining (local parquet shards).

* ``MajorTOMDataset`` / ``MajorTOMIterableDataset``      Core-S2L2A, 12 optical bands
* ``MajorTOMS1Dataset`` / ``MajorTOMS1IterableDataset``  Core-S1RTC, vv, vh and their ratio in dB

A sample is one random ``crop_size`` window of one product, normalised per
channel. The map-style datasets return one crop per product (val / test); the
iterable ones decode each product once and emit several crops (training).
Shards are split 98 / 1 / 1 into train / val / test (the paper's split ships in
src/data/splits/), and training can be restricted to a curation keep-list
(``keep_rows_path``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
import warnings
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import rasterio
import torch
import torch.distributed as dist
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, get_worker_info

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

_PARQUET_HANDLES_LRU = 16
_ROW_GROUP_LRU = 4
_DECODE_THREADS = 4
# Startup shard scans are latency-bound (many tiny reads per shard), so use many threads.
_SCAN_WORKERS = max(1, int(os.environ.get("MAJORTOM_SCAN_WORKERS", "48")))
# A failed sample is retried this far away, so retries land on other products.
_RETRY_STRIDE = 1_000_003
# Crops are sampled in the grid of the 10 m bands and mapped to each band's resolution.
_REF_GRID = 1068
# Keep-lists join on (grid_cell, sensing time): shards call it product_datetime,
# keep-lists timestamp. product_id differs between the image and embedding releases.
_SHARD_KEY_COLUMNS = ["grid_cell", "product_datetime"]
_KEEP_KEY_COLUMNS = ["grid_cell", "timestamp"]
_GRID_CELL_COLUMN = "grid_cell"

BAND_INFO: Dict[str, Dict] = {
    "B01": {"desc": "Coastal aerosol",        "wavelength_nm": 442.7,  "resolution_m": 60},
    "B02": {"desc": "Blue",                   "wavelength_nm": 492.4,  "resolution_m": 10},
    "B03": {"desc": "Green",                  "wavelength_nm": 559.8,  "resolution_m": 10},
    "B04": {"desc": "Red",                    "wavelength_nm": 664.6,  "resolution_m": 10},
    "B05": {"desc": "Vegetation red edge 1",  "wavelength_nm": 704.1,  "resolution_m": 20},
    "B06": {"desc": "Vegetation red edge 2",  "wavelength_nm": 740.5,  "resolution_m": 20},
    "B07": {"desc": "Vegetation red edge 3",  "wavelength_nm": 782.8,  "resolution_m": 20},
    "B08": {"desc": "NIR",                    "wavelength_nm": 832.8,  "resolution_m": 10},
    "B8A": {"desc": "Narrow NIR",             "wavelength_nm": 864.7,  "resolution_m": 20},
    "B09": {"desc": "Water vapour",           "wavelength_nm": 945.1,  "resolution_m": 60},
    "B11": {"desc": "SWIR 1",                 "wavelength_nm": 1613.7, "resolution_m": 20},
    "B12": {"desc": "SWIR 2",                 "wavelength_nm": 2202.4, "resolution_m": 20},
}

ALL_BANDS = sorted(list(BAND_INFO.keys()))


def collate_fn(batch):
    return torch.stack(batch, dim=0)


class MajorTOMDataset(Dataset):
    """Major-TOM Core-S2L2A: one random crop of one product per sample.

    Args:
        root: directory of parquet shards.
        split: "train", "val" or "test".
        crop_size: side of the returned crop, in pixels.
        norm_path: directory holding (or receiving) the per-channel statistics.
        norm_max_samples: products used to compute them when missing (0 = all).
        keep_rows_path: optional keep-list parquet restricting the samples.
        keep_match: "row" joins on (grid_cell, timestamp); "cell" on grid_cell
            alone, for a keep-list built on another sensor. Default per sensor.
        split_file: JSON listing the val and test shard file names (every other
            shard is train), e.g. src/data/splits/majortom_s2.json, the split of
            the paper. Without it, shards are split by a hash of their file name.
        decode_threads: threads decoding a product's bands in parallel.
    """

    DEFAULT_BANDS: List[str] = ALL_BANDS
    NORM_FILENAME: str = "NORM_s2l2a.json"
    EXTRA_CHANNELS: List[str] = []          # channels derived from the bands
    KEEP_MATCH: str = "row"
    SEED: int = 42                          # split hashing and streaming order

    def __init__(
        self,
        root: str | Path,
        transform=None,
        split: str = "train",
        norm_path: str = None,
        norm_max_samples: int = 0,
        keep_rows_path: Optional[str] = None,
        keep_match: Optional[str] = None,
        split_file: Optional[str] = None,
        crop_size: int = 256,
        decode_threads: int = _DECODE_THREADS,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.decode_threads = max(1, int(decode_threads))
        self.bands = self.DEFAULT_BANDS
        self.channel_names = list(self.bands) + list(self.EXTRA_CHANNELS)
        self.transform = transform
        self.seed = self.SEED
        self.split = split.lower()
        self.norm_max_samples = int(norm_max_samples)
        self.crop_size = int(crop_size)
        self.keep_rows_path = keep_rows_path
        self.keep_match = str(keep_match or self.KEEP_MATCH).lower()
        assert self.keep_match in ("row", "cell"), f"keep_match must be 'row' or 'cell', got {self.keep_match!r}"
        assert self.split in ("train", "val", "test"), "split must be 'train', 'val' or 'test'"
        self.keep_stats: Optional[Dict[str, float]] = None

        shards = sorted(self.root.glob("*.parquet"))
        if not shards:
            raise FileNotFoundError(f"No parquet shards in {self.root}")
        print(f"Found {len(shards)} shards. Reading shard sizes ...", flush=True)
        self._shards: List[Path] = [Path(s) for s in shards]
        self._split_names, self._split_tag = self._load_split_file(split_file)
        self._fingerprint = self._shard_fingerprint()
        self._rows_per_shard: List[int] = self._shard_sizes()

        missing = [b for b in self.bands
                   if b not in set(pq.ParquetFile(self._shards[0]).schema_arrow.names)]
        if missing:
            raise ValueError(f"Bands {missing} are not in {self._shards[0]}")

        cached = self._load_keep_index_cache()
        if cached is not None:
            shard_idx, row_idx, meta = cached
            self._row_index = [(self._shards[int(si)], int(r)) for si, r in zip(shard_idx, row_idx)]
            self._len = len(self._row_index)
            self._report_keep_split(int(meta["fragments_in_split"]), int(meta["fragments_kept"]),
                                    int(meta["keep_list_keys"]))
        else:
            self._build_index()

        # Per-process state, rebuilt lazily in each DataLoader worker.
        self._parquet_cache: "OrderedDict[Path, pq.ParquetFile]" = OrderedDict()
        self._rowgroup_cache: "OrderedDict[Tuple[Path, int], object]" = OrderedDict()
        self._thread_pool: Optional[ThreadPoolExecutor] = None
        self.norm = None
        if norm_path is not None:
            self.norm_path = os.path.join(norm_path, self.NORM_FILENAME)
            if not os.path.exists(self.norm_path):
                # Always from the train split and the full data, so every split and
                # every keep-list shares the same statistics.
                norm_rows = self._split_row_index("train")
                n_use = min(len(norm_rows), self.norm_max_samples) if self.norm_max_samples > 0 else len(norm_rows)
                print(f"No norm file at {self.norm_path} -- computing it over {n_use:,} of "
                      f"{len(norm_rows):,} train products (src/compute_norm.py is faster).", flush=True)
                self._compute_norm_vals(norm_rows, max_samples=self.norm_max_samples)
            else:
                with open(self.norm_path) as f:
                    loaded = json.load(f)
                self._validate_norm_metadata(loaded)
                self.norm = self._subset_norm_to_bands(loaded)
            self.norm = {k: torch.tensor(v).unsqueeze(1).unsqueeze(2)
                         for k, v in self.norm.items() if k in ("mean", "std")}
        self.collate_fn = collate_fn

    def _build_index(self) -> None:
        """(shard, row) of every sample of this split, filtered by the keep-list."""
        keep_rows = self._load_keep_rows()
        in_split = [self._in_split(p) for p in self._shards]
        keys_by_shard: Dict[Path, List] = {}
        if keep_rows is not None:
            reader = self._shard_keys if self.keep_match == "row" else self._shard_cells
            todo = [p for p, keep in zip(self._shards, in_split) if keep]
            keys_by_shard = dict(zip(todo, self._parallel_scan(reader, todo, "keep-list join")))

        self._row_index = []
        n_matched = n_in_split = 0
        for shard_path, nrows, keep_shard in zip(self._shards, self._rows_per_shard, in_split):
            if not keep_shard:
                continue
            shard_keys = keys_by_shard.get(shard_path) if keep_rows is not None else None
            for r in range(nrows):
                n_in_split += 1
                if keep_rows is not None:
                    if shard_keys[r] not in keep_rows:
                        continue
                    n_matched += 1
                self._row_index.append((shard_path, r))
        self._len = len(self._row_index)

        if keep_rows is None:
            print(f"Split='{self.split}' → samples: {self._len:,}", flush=True)
            return
        if n_matched == 0:
            on = "(grid_cell, timestamp)" if self.keep_match == "row" else "grid_cell"
            raise ValueError(f"Keep-list {self.keep_rows_path} matched no row of split '{self.split}' "
                             f"joining on {on}. A keep-list built on another sensor needs keep_match='cell'.")
        self._report_keep_split(n_in_split, n_matched, len(keep_rows))
        self._save_keep_index_cache()

    # -- startup scans, cached on disk under <root>/.index_cache -------------
    def _parallel_scan(self, fn, items: List, label: str, workers: Optional[int] = None) -> List:
        """Thread-pool map that reports progress once a scan takes more than ~10 s."""
        workers = _SCAN_WORKERS if workers is None else workers
        total = len(items)
        if total == 0:
            return []
        results: List = [None] * total
        t0, step, done = time.time(), max(1, total // 10), 0
        with ThreadPoolExecutor(max_workers=min(workers, total)) as ex:
            futures = {ex.submit(fn, item): i for i, item in enumerate(items)}
            for fut in as_completed(futures):
                results[futures[fut]] = fut.result()
                done += 1
                if done % step == 0 and done < total and (elapsed := time.time() - t0) > 10.0:
                    print(f"  {label}: {done:,}/{total:,} ({100.0 * done / total:.0f}%), "
                          f"~{(total - done) / max(done / elapsed, 1e-9):.0f}s left", flush=True)
        return results

    def _shard_fingerprint(self) -> str:
        """Name, size and mtime of every shard: invalidates the caches when data changes."""
        h = hashlib.sha1()
        for p in self._shards:
            try:
                st = p.stat()
                h.update(f"{p.name}:{st.st_size}:{st.st_mtime_ns}\n".encode("utf-8"))
            except OSError:
                h.update(f"{p.name}:?\n".encode("utf-8"))
        return h.hexdigest()[:16]

    def _cache_dir(self) -> Optional[Path]:
        """<root>/.index_cache, or, for read-only data, $MAJORTOM_INDEX_CACHE (default
        ~/.cache/majortom_index) / <hash of root>. None if nothing is writable."""
        tag = hashlib.sha1(str(self.root.resolve()).encode("utf-8")).hexdigest()[:12]
        fallback = Path(os.environ.get("MAJORTOM_INDEX_CACHE", Path.home() / ".cache" / "majortom_index"))
        for d in (self.root / ".index_cache", fallback / tag):
            try:
                d.mkdir(parents=True, exist_ok=True)
                if os.access(d, os.W_OK):
                    return d
            except OSError:
                continue
        return None

    @staticmethod
    def _atomic_write(path: Path, write_fn) -> bool:
        """Write through a per-process temp file + rename, so concurrent ranks never publish half a file."""
        tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
        try:
            write_fn(tmp)
            os.replace(tmp, path)
            return True
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass
            return False

    def _shard_sizes(self) -> List[int]:
        cdir = self._cache_dir()
        cpath = cdir / f"sizes_{self._fingerprint}.json" if cdir else None
        if cpath is not None and cpath.exists():
            try:
                rows = json.loads(cpath.read_text())["rows"]
                if len(rows) == len(self._shards):
                    print(f"Shard sizes: reused {cpath.name}", flush=True)
                    return [int(r) for r in rows]
            except (OSError, ValueError, KeyError):
                pass
        rows = self._parallel_scan(lambda p: pq.ParquetFile(p).metadata.num_rows, self._shards, "shard sizes")
        if cpath is not None:
            self._atomic_write(cpath, lambda t: t.write_text(json.dumps({"rows": rows})))
        return rows

    def _keep_cache_path(self) -> Optional[Path]:
        cdir = self._cache_dir()
        if cdir is None or self.keep_rows_path is None:
            return None
        try:
            kst = os.stat(self.keep_rows_path)
        except OSError:
            return None
        key = (f"{self._fingerprint}|{os.path.abspath(self.keep_rows_path)}|{kst.st_size}|"
               f"{kst.st_mtime_ns}|{self.keep_match}|{self.split}|{self._split_tag}|{self.seed}")
        return cdir / f"keepidx_{hashlib.sha1(key.encode('utf-8')).hexdigest()[:16]}.npz"

    def _load_keep_index_cache(self):
        cpath = self._keep_cache_path()
        if cpath is None or not cpath.exists():
            return None
        try:
            with np.load(cpath, allow_pickle=False) as z:
                shard_idx, row_idx = z["shard_idx"], z["row_idx"]
                meta = {k: int(z[k]) for k in ("fragments_in_split", "fragments_kept", "keep_list_keys")}
            if len(shard_idx) != len(row_idx) or (len(shard_idx) and int(shard_idx.max()) >= len(self._shards)):
                return None
            print(f"Keep-list index: reused {cpath.name}", flush=True)
            return shard_idx, row_idx, meta
        except (OSError, ValueError, KeyError):
            return None

    def _save_keep_index_cache(self) -> None:
        cpath = self._keep_cache_path()
        if cpath is None or self.keep_stats is None:
            return
        order = {p: i for i, p in enumerate(self._shards)}
        shard_idx = np.fromiter((order[p] for p, _ in self._row_index), dtype=np.int32, count=self._len)
        row_idx = np.fromiter((r for _, r in self._row_index), dtype=np.int32, count=self._len)

        def _write(tmp: Path) -> None:
            with open(tmp, "wb") as fh:       # a path would get ".npz" appended
                np.savez(fh, shard_idx=shard_idx, row_idx=row_idx,
                         fragments_in_split=self.keep_stats["fragments_in_split"],
                         fragments_kept=self.keep_stats["fragments_kept"],
                         keep_list_keys=self.keep_stats["keep_list_keys"])
        if self._atomic_write(cpath, _write):
            print(f"Keep-list index: cached to {cpath.name}", flush=True)

    def _report_keep_split(self, n_in_split: int, n_matched: int, n_keys: int) -> None:
        frac = n_matched / max(1, n_in_split)
        self.keep_stats = {"split": self.split, "keep_match": self.keep_match, "keep_list_keys": n_keys,
                           "fragments_in_split": n_in_split, "fragments_kept": n_matched, "fraction_kept": frac}
        print(f"Split='{self.split}' (keep-list, match={self.keep_match}) → samples: {self._len:,} of "
              f"{n_in_split:,} in-split fragments = {100.0 * frac:.2f}% of the dataset used "
              f"(keep-list holds {n_keys:,} keys)", flush=True)

    # -- split and keep-list --------------------------------------------------
    def _hash_u32(self, s: str) -> int:
        return zlib.crc32(s.encode("utf-8")) & 0xFFFFFFFF

    def _load_split_file(self, split_file: Optional[str]):
        """({"val": names, "test": names}, cache tag) from a split file, or (None, "shardname")."""
        if not split_file:
            return None, "shardname"
        with open(split_file) as f:
            d = json.load(f)
        names = {"val": set(d["val"]), "test": set(d["test"])}
        found = {p.name for p in self._shards}
        missing = sorted((names["val"] | names["test"]) - found)
        if missing or ("n_shards" in d and int(d["n_shards"]) != len(self._shards)):
            warnings.warn(f"{split_file} describes {d.get('n_shards')} shards and {len(missing)} of its val/test "
                          f"shards are missing from {self.root} ({len(self._shards)} shards): the split will "
                          f"differ from the paper's.")
        tag = hashlib.sha1(json.dumps([sorted(names["val"]), sorted(names["test"])]).encode()).hexdigest()[:12]
        return names, f"splitfile-{tag}"

    def _in_split(self, shard: Path, split: Optional[str] = None) -> bool:
        """98 / 1 / 1 train / val / test split of the shards: from the split file, else hashed on the file name."""
        split = self.split if split is None else split
        if self._split_names is not None:
            if split in ("val", "test"):
                return shard.name in self._split_names[split]
            return shard.name not in self._split_names["val"] and shard.name not in self._split_names["test"]
        u = self._hash_u32(f"{self.seed}|shard|{shard.name}") / 2**32
        if split == "train":
            return u < 0.98
        if split == "val":
            return 0.98 <= u < 0.99
        return u >= 0.99

    def _split_row_index(self, split: str) -> List[Tuple[Path, int]]:
        """Every (shard, row) of ``split``, ignoring the keep-list."""
        return [(p, r) for p, n in zip(self._shards, self._rows_per_shard)
                if self._in_split(p, split) for r in range(n)]

    @staticmethod
    def _row_key(grid_cell, sensing_datetime) -> tuple:
        return (str(grid_cell), str(sensing_datetime))

    def _shard_keys(self, shard_path: Path) -> List[tuple]:
        tbl = pq.read_table(shard_path, columns=_SHARD_KEY_COLUMNS)
        cols = [tbl[c].to_numpy(zero_copy_only=False) for c in _SHARD_KEY_COLUMNS]
        return [self._row_key(*vals) for vals in zip(*cols)]

    def _shard_cells(self, shard_path: Path) -> List[str]:
        tbl = pq.read_table(shard_path, columns=[_GRID_CELL_COLUMN])
        return [str(v) for v in tbl[_GRID_CELL_COLUMN].to_numpy(zero_copy_only=False)]

    def _load_keep_rows(self) -> Optional[set]:
        """Join keys of the keep-list, or None when there is none."""
        if self.keep_rows_path is None:
            return None
        if self.keep_match == "cell":
            tbl = pq.read_table(self.keep_rows_path, columns=[_GRID_CELL_COLUMN])
            keep = {str(v) for v in tbl[_GRID_CELL_COLUMN].to_numpy(zero_copy_only=False)}
        else:
            tbl = pq.read_table(self.keep_rows_path, columns=_KEEP_KEY_COLUMNS)
            cols = [tbl[c].to_numpy(zero_copy_only=False) for c in _KEEP_KEY_COLUMNS]
            keep = {self._row_key(*vals) for vals in zip(*cols)}
        print(f"Loaded keep-list ({self.keep_match}-match): {len(keep):,} keys from {self.keep_rows_path}",
              flush=True)
        return keep

    # -- normalisation ----------------------------------------------------------
    def _norm_metadata(self) -> Dict:
        """Extra keys stored in the norm file (S1 records its units)."""
        return {}

    def _validate_norm_metadata(self, loaded: Dict) -> None:
        return None

    def _subset_norm_to_bands(self, loaded: Dict) -> Dict[str, List[float]]:
        """Mean / std in ``channel_names`` order, matched by name when the file lists its bands."""
        if "bands" in loaded:
            saved = list(loaded["bands"])
            try:
                idx = [saved.index(b) for b in self.channel_names]
            except ValueError as e:
                raise ValueError(f"{self.norm_path} lacks a channel ({e}); it has {saved}")
            return {"mean": [float(loaded["mean"][i]) for i in idx], "std": [float(loaded["std"][i]) for i in idx]}
        if len(loaded["mean"]) != len(self.channel_names):
            raise ValueError(f"{self.norm_path} has {len(loaded['mean'])} channels, "
                             f"{len(self.channel_names)} are needed, and no band names to match them by")
        return {"mean": list(loaded["mean"]), "std": list(loaded["std"])}

    def _compute_norm_vals(self, row_index: List[Tuple[Path, int]], max_samples: int = 0):
        """Pooled per-pixel mean / std over native-resolution products (Chan's update), evenly sampled."""
        n_rows = len(row_index)
        if n_rows <= 0:
            raise ValueError("Cannot compute norm on an empty split.")
        n_use = max(1, min(n_rows, max_samples)) if max_samples and max_samples > 0 else n_rows
        rows = range(n_rows) if n_use >= n_rows else np.linspace(0, n_rows - 1, n_use, dtype=np.int64).tolist()

        pool = self._get_thread_pool()
        mean = m2 = None
        count = 0
        for i in rows:
            path, row_idx = row_index[int(i)]
            row = self._get_row(path, row_idx)
            arrays = self._transform_norm_bands(list(pool.map(lambda b: self._decode_band(row, b), self.bands)))
            arrays = arrays + self._derive_norm_arrays(arrays)
            x_mean = torch.tensor([float(a.astype(np.float64).mean()) for a in arrays], dtype=torch.float64)
            x_var = torch.tensor([float(a.astype(np.float64).var()) for a in arrays], dtype=torch.float64)
            if mean is None:
                mean, m2, count = x_mean, x_var, 1
            else:
                count += 1
                delta = x_mean - mean
                mean = mean + delta / count
                m2 = m2 + x_var + (delta * delta) * (count - 1) / count
        std = torch.sqrt((m2 / count).clamp_min(0))
        norm_vals = {"bands": list(self.channel_names), "mean": [float(v) for v in mean],
                     "std": [float(v) for v in std], **self._norm_metadata()}
        # every rank writes it: publish through a rename so readers never see a partial file
        os.makedirs(os.path.dirname(self.norm_path), exist_ok=True)
        tmp_path = f"{self.norm_path}.tmp.{os.getpid()}"
        with open(tmp_path, "w") as file:
            file.write(json.dumps(norm_vals, indent=4))
        os.replace(tmp_path, self.norm_path)
        self.norm = {"mean": norm_vals["mean"], "std": norm_vals["std"]}

    # -- reading and decoding ---------------------------------------------------
    def __getstate__(self):
        state = self.__dict__.copy()
        state["_parquet_cache"] = OrderedDict()
        state["_rowgroup_cache"] = OrderedDict()
        state["_thread_pool"] = None
        return state

    def _get_parquet(self, path: Path) -> pq.ParquetFile:
        cache = self._parquet_cache
        pf = cache.get(path)
        if pf is not None:
            cache.move_to_end(path)
            return pf
        pf = cache[path] = pq.ParquetFile(path)
        while len(cache) > _PARQUET_HANDLES_LRU:
            cache.popitem(last=False)
        return pf

    def _get_row_group(self, path: Path, rg_id: int):
        key = (path, rg_id)
        cache = self._rowgroup_cache
        tbl = cache.get(key)
        if tbl is not None:
            cache.move_to_end(key)
            return tbl
        tbl = cache[key] = self._get_parquet(path).read_row_group(rg_id, columns=self.bands)
        while len(cache) > _ROW_GROUP_LRU:
            cache.popitem(last=False)
        return tbl

    def _get_row(self, path: Path, row_idx: int):
        rows_per_group = self._get_parquet(path).metadata.row_group(0).num_rows
        return self._get_row_group(path, row_idx // rows_per_group).slice(row_idx % rows_per_group, 1)

    def _get_thread_pool(self) -> ThreadPoolExecutor:
        if self._thread_pool is None:
            self._thread_pool = ThreadPoolExecutor(max_workers=min(self.decode_threads, max(1, len(self.bands))))
        return self._thread_pool

    def __len__(self) -> int:
        return self._len

    def _decode_band(self, row, band: str) -> np.ndarray:
        """Full native-resolution decode of one band (uint16 for S2, float32 for S1)."""
        if band not in row.column_names:
            raise KeyError(f"Band {band!r} missing from row (columns: {row.column_names})")
        with rasterio.io.MemoryFile(row[band][0].as_py()) as mf:
            with mf.open() as ds:
                return ds.read(1)

    # Units conversion (S1: linear power -> dB), applied before derived channels.
    def _transform_bands(self, band_tensors: List[Tensor]) -> List[Tensor]:
        return band_tensors

    def _transform_norm_bands(self, band_arrays: List[np.ndarray]) -> List[np.ndarray]:
        return band_arrays

    # Channels derived from the bands (S1: the vv/vh ratio), for crops and for the statistics.
    def _derive_channels(self, band_tensors: List[Tensor]) -> List[Tensor]:
        return []

    def _derive_norm_arrays(self, band_arrays: List[np.ndarray]) -> List[np.ndarray]:
        return []

    def _crop_bounds(self, h: int, w: int, y0_ref: int, x0_ref: int) -> Tuple[int, int, int, int]:
        """A ``crop_size`` window of the reference grid, mapped onto an (h, w) band."""
        cs = self.crop_size
        sy, sx = h / _REF_GRID, w / _REF_GRID
        y0 = max(0, min(h - 1, int(np.floor(y0_ref * sy))))
        x0 = max(0, min(w - 1, int(np.floor(x0_ref * sx))))
        y1 = max(y0 + 1, min(h, int(np.ceil((y0_ref + cs) * sy))))
        x1 = max(x0 + 1, min(w, int(np.ceil((x0_ref + cs) * sx))))
        return y0, x0, y1, x1

    def _resize_crop(self, crop_np: np.ndarray) -> torch.Tensor:
        cs = self.crop_size
        crop_np = crop_np.astype(np.float32, copy=False)
        if crop_np.shape == (cs, cs):
            return torch.from_numpy(crop_np)
        t = torch.from_numpy(crop_np).unsqueeze(0).unsqueeze(0)
        t = torch.nn.functional.interpolate(t, size=(cs, cs), mode="bilinear", align_corners=False)
        return t.squeeze(0).squeeze(0).to(torch.float32)

    def _read_crop_band(self, row, band: str, y0_ref: int, x0_ref: int) -> torch.Tensor:
        """Decode only the crop window of one band (a windowed read), resized to crop_size."""
        if band not in row.column_names:
            raise KeyError(f"Band {band!r} missing from row (columns: {row.column_names})")
        with rasterio.io.MemoryFile(row[band][0].as_py()) as mf:
            with mf.open() as ds:
                y0, x0, y1, x1 = self._crop_bounds(ds.height, ds.width, y0_ref, x0_ref)
                crop_np = ds.read(1, window=Window(col_off=x0, row_off=y0, width=x1 - x0, height=y1 - y0))
        return self._resize_crop(crop_np)

    def _sample_window(self) -> Tuple[int, int]:
        """Random crop origin in the reference grid, shared by all bands."""
        max_off = max(0, _REF_GRID - self.crop_size)
        y0_ref = int(torch.randint(0, max_off + 1, (1,)).item())
        x0_ref = int(torch.randint(0, max_off + 1, (1,)).item())
        return y0_ref, x0_ref

    def _crop_from_row(self, row, y0_ref: int, x0_ref: int) -> Tensor:
        """Crop, convert units, add derived channels, normalise."""
        pool = self._get_thread_pool()
        arrays = list(pool.map(lambda b: self._read_crop_band(row, b, y0_ref, x0_ref), self.bands))
        arrays = self._transform_bands(arrays)
        image_tensor = torch.stack(arrays + self._derive_channels(arrays), dim=0)
        if self.norm is not None:
            image_tensor = (image_tensor - self.norm["mean"]) / self.norm["std"]
        return image_tensor

    def _load(self, idx: int) -> Tensor:
        path, row_idx = self._row_index[idx]
        y0_ref, x0_ref = self._sample_window()
        return self._crop_from_row(self._get_row(path, row_idx), y0_ref, x0_ref)

    def __getitem__(self, idx: int) -> Tensor:
        target = int(idx)
        if target < 0 or target >= len(self):
            raise IndexError(idx)
        # A corrupt product usually fails for every crop, so retry on distant products.
        n, last_err = len(self), None
        for j in range(8):
            try:
                image_tensor = self._load((target + j * _RETRY_STRIDE) % n)
                break
            except Exception as e:
                last_err = e
        else:
            raise RuntimeError(f"Failed to load any of the 8 tiles starting at idx={idx}") from last_err
        if self.transform is not None:
            image_tensor = self.transform(image_tensor)
        return image_tensor


# ---------------------------------------------------------------------------
# Sentinel-1. Core-S1RTC stores linear power, the S1 benchmarks (Sen1Floods11,
# BigEarthNet-S1) dB; every loader converts to OUTPUT_UNITS_DEFAULT on load so
# pretraining and evaluation see the same radiometry.
S1_UNITS = ("linear", "db")
OUTPUT_UNITS_DEFAULT = "db"
_S1_DB_FLOOR = 1e-5          # -50 dB: keeps zeros (nodata, radar shadow) finite
_S1_RATIO_EPS = 1e-10        # linear vv/vh ratio: guard and clip, vh ~ 0 over calm water
_S1_RATIO_CLAMP = 1e4


def _to_db(x):
    """Linear power -> dB, for a NumPy array or a torch tensor."""
    if isinstance(x, np.ndarray):
        return (10.0 * np.log10(np.maximum(x, _S1_DB_FLOOR))).astype(np.float32)
    return 10.0 * torch.log10(torch.clamp(x, min=_S1_DB_FLOOR))


def _vv_vh_ratio(vv, vh):
    """vv / vh in linear power, clipped."""
    ratio = vv / (vh + _S1_RATIO_EPS)
    if isinstance(ratio, np.ndarray):
        return np.clip(ratio, -_S1_RATIO_CLAMP, _S1_RATIO_CLAMP).astype(np.float32)
    return torch.clamp(ratio, -_S1_RATIO_CLAMP, _S1_RATIO_CLAMP)


def _vv_vh_ratio_db(vv_db, vh_db):
    """The ratio in dB is a difference (a quotient of dB values would be meaningless)."""
    return vv_db - vh_db


def s1_convert_units(arrays, source_units: str, output_units: str):
    """Convert per-band arrays or tensors between S1 units (only linear -> dB is needed)."""
    if source_units == output_units:
        return list(arrays)
    if source_units == "linear" and output_units == "db":
        return [_to_db(a) for a in arrays]
    raise ValueError(f"Unsupported S1 unit conversion {source_units!r} -> {output_units!r}.")


def s1_ratio_channel(vv, vh, units: str):
    """The third S1 channel, in ``units``."""
    return _vv_vh_ratio_db(vv, vh) if units == "db" else _vv_vh_ratio(vv, vh)


class MajorTOMS1Dataset(MajorTOMDataset):
    """Major-TOM Core-S1RTC: channels (vv, vh, vv_vh_ratio), in dB by default.

    The norm file records its units and loading refuses one that disagrees with
    ``output_units``. Keep-lists default to a grid-cell join, so an S2 keep-list
    applies directly; use ``keep_match="row"`` for one built on S1 embeddings.
    """

    DEFAULT_BANDS: List[str] = ["vv", "vh"]
    EXTRA_CHANNELS: List[str] = ["vv_vh_ratio"]
    SOURCE_UNITS: str = "linear"
    NORM_FILENAME: str = "NORM_s1.json"
    KEEP_MATCH: str = "cell"

    def __init__(self, *args, output_units: str = OUTPUT_UNITS_DEFAULT, **kwargs) -> None:
        self.output_units = str(output_units).lower()     # needed by the norm computation in super()
        assert self.output_units in S1_UNITS, f"output_units must be one of {S1_UNITS}, got {output_units!r}"
        super().__init__(*args, **kwargs)

    def _norm_metadata(self) -> Dict:
        return {"units": self.output_units}

    def _validate_norm_metadata(self, loaded: Dict) -> None:
        saved = loaded.get("units")
        if saved is None:
            raise ValueError(f"{self.norm_path} has no 'units' key; delete it to recompute it.")
        if str(saved).lower() != self.output_units:
            raise ValueError(f"{self.norm_path} holds {saved!r} statistics but this dataset emits "
                             f"{self.output_units!r}. Recompute it with "
                             f"`src/compute_norm.py --sensor s1 --s1_units {self.output_units}`.")

    def _transform_bands(self, band_tensors: List[Tensor]) -> List[Tensor]:
        return s1_convert_units(band_tensors, self.SOURCE_UNITS, self.output_units)

    def _transform_norm_bands(self, band_arrays: List[np.ndarray]) -> List[np.ndarray]:
        return s1_convert_units(band_arrays, self.SOURCE_UNITS, self.output_units)

    def _ratio_inputs(self, arrs):
        return arrs[self.bands.index("vv")], arrs[self.bands.index("vh")]

    def _derive_channels(self, band_tensors: List[Tensor]) -> List[Tensor]:
        vv, vh = self._ratio_inputs(band_tensors)
        return [s1_ratio_channel(vv, vh, self.output_units)]

    def _derive_norm_arrays(self, band_arrays: List[np.ndarray]) -> List[np.ndarray]:
        vv, vh = self._ratio_inputs(band_arrays)
        return [s1_ratio_channel(vv.astype(np.float64), vh.astype(np.float64), self.output_units)]


class _StreamingMixin(IterableDataset):
    """Multi-crop streaming for training.

    A Major-TOM product is one ~9 MB row group; decoding it for a single crop
    dominates the cost. Here each product is decoded once and yields
    ``crops_per_tile`` random crops, drawn in random order from a pool of
    ``resident_tiles`` decoded products so a product's crops are not emitted
    back-to-back. Products are shuffled globally each epoch and strided across
    (rank, worker), so every worker reads a disjoint set.
    """

    def __init__(self, *args, crops_per_tile: int = 8, resident_tiles: int = 8, **kwargs) -> None:
        self.crops_per_tile = max(1, int(crops_per_tile))
        self.resident_tiles = max(1, int(resident_tiles))
        # Set by DataModule.train_dataloader: the DDP (rank, world) -- the workers have no process
        # group of their own -- and a shared value holding the trainer's epoch, so a resumed run
        # continues the same sequence of products and crops as an uninterrupted one.
        self._rank_world: Optional[Tuple[int, int]] = None
        self._shared_epoch = None
        self._stream_epoch = 0
        # Set by set_epoch_length: cycle the data to fill a fixed number of steps.
        self._epoch_iters: Optional[int] = None
        self._epoch_batch: Optional[int] = None
        super().__init__(*args, **kwargs)

    def set_epoch_length(self, iters: int, per_rank_batch: int) -> None:
        """Pin an epoch to ``iters`` optimizer steps whatever the keep-list size, by cycling products."""
        self._epoch_iters = int(iters)
        self._epoch_batch = int(per_rank_batch)

    def __len__(self) -> int:
        if self._epoch_iters is not None and self._epoch_batch is not None:
            return self._epoch_iters * self._epoch_batch
        return super().__len__()

    def _dist_rank_world(self) -> Tuple[int, int]:
        if self._rank_world is not None:
            return self._rank_world
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    @staticmethod
    def _worker_id_count() -> Tuple[int, int]:
        info = get_worker_info()
        return (0, 1) if info is None else (info.id, info.num_workers)

    def _decode_tile(self, path: Path, row_idx: int) -> Optional[List[np.ndarray]]:
        """All bands of one product at native resolution, or None if it cannot be decoded."""
        try:
            row = self._get_row(path, row_idx)
            return list(self._get_thread_pool().map(lambda b: self._decode_band(row, b), self.bands))
        except Exception:
            return None

    def _crop_from_arrays(self, arrays: List[np.ndarray], y0_ref: int, x0_ref: int) -> Tensor:
        """Same steps as ``_crop_from_row`` (crop, units, derived channels, normalise), on decoded bands."""
        band_crops = []
        for a in arrays:
            y0, x0, y1, x1 = self._crop_bounds(*a.shape, y0_ref, x0_ref)
            band_crops.append(self._resize_crop(a[y0:y1, x0:x1]))
        band_crops = self._transform_bands(band_crops)
        image_tensor = torch.stack(band_crops + self._derive_channels(band_crops), dim=0)
        if self.norm is not None:
            image_tensor = (image_tensor - self.norm["mean"]) / self.norm["std"]
        return image_tensor

    def __iter__(self):
        rows = self._row_index
        epoch = self._stream_epoch
        if self._shared_epoch is not None and self._shared_epoch.value >= 0:
            epoch = int(self._shared_epoch.value)
        self._stream_epoch = epoch + 1
        rank, world = self._dist_rank_world()
        worker_id, num_workers = self._worker_id_count()
        total = max(1, world * num_workers)
        gid = rank * num_workers + worker_id
        base_epoch_seed = (int(self.seed) * 2654435761 + epoch) & 0xFFFFFFFF

        def _shard_for_cycle(cyc: int) -> List[int]:
            seed = base_epoch_seed if cyc == 0 else (base_epoch_seed * 2654435761 + cyc) & 0xFFFFFFFF
            order = list(range(len(rows)))
            random.Random(seed).shuffle(order)
            return order[gid::total]

        per_worker_target = (math.ceil(self._epoch_iters / num_workers) * self._epoch_batch
                             if self._epoch_iters is not None and self._epoch_batch is not None else None)
        my_rows, cycle = _shard_for_cycle(0), 0
        rng = random.Random(base_epoch_seed ^ ((gid + 1) * 0x9E3779B1))
        P, C = self.resident_tiles, self.crops_per_tile
        resident: List[list] = []            # [decoded bands, crops left]
        next_i = emitted = 0

        def _refill():
            nonlocal next_i, my_rows, cycle
            misses = 0
            while len(resident) < P:
                if next_i >= len(my_rows):
                    if per_worker_target is None:
                        break                # single pass
                    cycle += 1
                    my_rows, next_i = _shard_for_cycle(cycle), 0
                    if not my_rows:
                        break
                path, row_idx = rows[my_rows[next_i]]
                next_i += 1
                arrays = self._decode_tile(path, row_idx)
                if arrays is None:
                    misses += 1
                    if misses > len(rows):   # nothing readable
                        break
                    continue
                misses = 0
                resident.append([arrays, C])

        _refill()
        while resident:
            k = rng.randrange(len(resident))
            entry = resident[k]
            arrays = entry[0]
            entry[1] -= 1
            if entry[1] <= 0:
                resident.pop(k)
                _refill()
            try:
                y0_ref, x0_ref = self._sample_window()
                image_tensor = self._crop_from_arrays(arrays, y0_ref, x0_ref)
            except Exception:
                continue
            if self.transform is not None:
                image_tensor = self.transform(image_tensor)
            emitted += 1
            yield image_tensor
            if per_worker_target is not None and emitted >= per_worker_target:
                return


class MajorTOMIterableDataset(_StreamingMixin, MajorTOMDataset):
    """Streaming, multi-crop Core-S2L2A (training)."""


class MajorTOMS1IterableDataset(_StreamingMixin, MajorTOMS1Dataset):
    """Streaming, multi-crop Core-S1RTC (training)."""
