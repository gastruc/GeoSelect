"""S2-NAIP Sentinel-2 (L1C) single-date images, for SSL pretraining.

One sample = one tile x date, 64 x 64 at 10 m, 10 bands in S2NAIP_BANDS order (UniverSat "s2"
order), z-scored with the index's norm.json. Images are read from the records written by the
S2-NAIP preparation step (``<root>/ready/*``: one fixed-size uint16 record per image, the 10 m
bands at 64 x 64 and the 20 m bands at 32 x 32), through an index directory:

    <index_dir>/tars.txt   record files (line = file id)   <index_dir>/train.npy  packed, shuffled
    <index_dir>/val.npy    held-out tiles (all dates)      <index_dir>/norm.json  per-band stats

A packed entry is (file id << 16) | row. The 20 m bands are upsampled 32 -> 64 bilinearly
(align_corners=False), like the other S2 loaders. No augmentation.

Training streams the index (S2NAIPReadyIterable). train.npy is shuffled once on disk; epoch e
reads the chunks that follow epoch e-1's, so a run walks through the archive without repeats
until it has seen every image once (pass 0), then continues over block-permuted passes. The
position comes from the trainer's epoch (shared by DataModule), so a resumed run continues the
same sequence. Each rank and worker takes every (world * workers)-th chunk; a chunk's records
are read in file order and shuffled in memory.

With ``device_decode=True`` the workers ship raw uint16 records and ``decode_batch`` does the
upsampling and z-scoring on the GPU (data.datamodule.DeviceDecodeDataModule).
"""
from __future__ import annotations

import functools
import json
import os
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import Dataset, IterableDataset, get_worker_info

S2NAIP_BANDS = ["B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"]
HI_LEN, LO_LEN = 4 * 64 * 64, 6 * 32 * 32
REC_LEN = HI_LEN + LO_LEN                          # uint16 per record (45,056 bytes)
HI_SLOTS = [0, 1, 2, 6]                            # record B02 B03 B04 B08 -> S2NAIP_BANDS
LO_SLOTS = [3, 4, 5, 7, 8, 9]                      # record B05 B06 B07 B8A B11 B12 -> S2NAIP_BANDS
ROW_BITS = 16
RAW_KEY = "s2naip_raw"                             # device_decode batches: {RAW_KEY, mean, std, ...}


def collate_fn(batch):
    return torch.stack(batch, dim=0)


def collate_raw(batch, mean: Tensor, std: Tensor):
    """Raw (REC_LEN,) uint16 records -> one batch dict, decoded on the device by decode_batch
    (data.datamodule.DeviceDecodeDataModule). The uint16 bits travel as int16 (torch's uint16
    support is partial); decode_batch reads them back as unsigned."""
    return {RAW_KEY: torch.from_numpy(np.stack(batch).view(np.int16)), "mean": mean, "std": std,
            "device_decode": "data.S2NAIPReady:decode_batch"}


def _assemble(r: Tensor, mean: Tensor, std: Tensor) -> Tensor:
    n = r.shape[0]
    hi = r[:, :HI_LEN].reshape(n, 4, 64, 64)
    lo = F.interpolate(r[:, HI_LEN:].reshape(n, 6, 32, 32), size=(64, 64), mode="bilinear",
                       align_corners=False)
    x = torch.empty(n, 10, 64, 64, dtype=r.dtype, device=r.device)
    x[:, HI_SLOTS] = hi
    x[:, LO_SLOTS] = lo
    return (x - mean.view(1, -1, 1, 1)) / std.view(1, -1, 1, 1)


def records_to_tensor(rec: np.ndarray, mean: Tensor, std: Tensor) -> Tensor:
    """(n, REC_LEN) uint16 -> (n, 10, 64, 64) float32, S2NAIP_BANDS order, z-scored (on CPU)."""
    return _assemble(torch.from_numpy(rec.astype(np.float32)), mean, std)


def decode_batch(batch: dict) -> Tensor:
    """Device-side twin of records_to_tensor for a collate_raw batch (already on the GPU)."""
    raw = batch[RAW_KEY]
    r = raw.to(torch.int32).bitwise_and_(0xFFFF).to(torch.float32)
    return _assemble(r, batch["mean"].to(r.device, torch.float32), batch["std"].to(r.device, torch.float32))


class _Records:
    """Record reader: an LRU of open files, opens and preads spread over `threads` threads (both
    release the GIL; on a parallel file system reading one record at a time is latency-bound)."""

    def __init__(self, ready_root: str, tars: List[str], max_open: int = 4096, threads: int = 16):
        self.ready_root, self.tars = ready_root, tars
        self.max_open, self.threads = max_open, max(1, int(threads))
        self._fds: "OrderedDict[int, int]" = OrderedDict()
        self._pool = ThreadPoolExecutor(self.threads) if self.threads > 1 else None

    def _open(self, tid: int) -> int:
        return os.open(os.path.join(self.ready_root, self.tars[tid]), os.O_RDONLY)

    def _ensure_open(self, tids: np.ndarray) -> None:
        need = []
        for t in tids.tolist():
            if t in self._fds:
                self._fds.move_to_end(t)
            else:
                need.append(t)
        if need:
            fds = self._pool.map(self._open, need) if self._pool is not None else map(self._open, need)
            for t, fd in zip(need, fds):
                self._fds[t] = fd
        # evict least recently used files, never one this read needs
        excess = len(self._fds) - max(self.max_open, len(tids))
        while excess > 0:
            _, fd = self._fds.popitem(last=False)
            os.close(fd)
            excess -= 1

    def read(self, packed: np.ndarray) -> np.ndarray:
        """(n, REC_LEN) uint16 for packed indices, in the given order (reads in file order)."""
        packed = np.asarray(packed)
        out = np.empty((len(packed), REC_LEN), np.uint16)
        if len(packed) == 0:
            return out
        tids = packed >> ROW_BITS
        offs = (packed & 0xFFFF).astype(np.int64) * (REC_LEN * 2)
        self._ensure_open(np.unique(tids))
        fds = self._fds

        def work(ix):
            for i in ix:
                n = os.preadv(fds[int(tids[i])], [out[i]], int(offs[i]))
                if n != REC_LEN * 2:
                    p = int(packed[i])
                    raise IOError(f"short read ({n} B) in {self.tars[p >> ROW_BITS]} row {p & 0xFFFF}")

        order = np.argsort(packed, kind="stable")
        if self._pool is None or len(order) < 64:
            work(order)
        else:
            list(self._pool.map(work, np.array_split(order, self.threads * 4)))
        return out

    def close(self):
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()
        if self._pool is not None:
            self._pool.shutdown(wait=False)


class _IndexMixin:
    def _load_index(self, root: str, index_dir: str, split: str, device_decode: bool = False):
        self.root, self.index_dir, self.split = root, index_dir, split
        with open(os.path.join(index_dir, "tars.txt")) as f:
            self.tars = [ln.strip() for ln in f if ln.strip()]
        with open(os.path.join(index_dir, "norm.json")) as f:
            nm = json.load(f)
        if nm.get("bands", S2NAIP_BANDS) != S2NAIP_BANDS:
            raise ValueError(f"norm.json bands {nm.get('bands')} != {S2NAIP_BANDS}")
        self.mean = torch.tensor(nm["mean"], dtype=torch.float32)
        self.std = torch.tensor(nm["std"], dtype=torch.float32).clamp_min(1e-6)
        self._index_path = os.path.join(index_dir, "train.npy" if split == "train" else "val.npy")
        self._index = None
        self.n_index = int(np.load(self._index_path, mmap_mode="r").shape[0])
        self.ready_root = os.path.join(root, "ready")
        self.device_decode = bool(device_decode)
        self.collate_fn = (functools.partial(collate_raw, mean=self.mean, std=self.std)
                           if self.device_decode else collate_fn)
        self.bands = list(S2NAIP_BANDS)

    def _check_transform(self):
        # device_decode ships raw records: a CPU transform has nothing to act on.
        if self.device_decode and self.transform is not None and type(self.transform).__name__ != "Identity":
            raise ValueError(f"device_decode=True needs an Identity transform, got {self.transform}")
        if self.device_decode:
            self.transform = None

    @property
    def index(self) -> np.ndarray:
        # Opened lazily as a memmap in each process: DataLoader workers are spawned, and a
        # pickled np.memmap would ship the whole 1.2 GB array to every worker.
        if self._index is None:
            self._index = np.load(self._index_path, mmap_mode="r")
        return self._index

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_index"] = None
        state.pop("_rec", None)
        return state


class S2NAIPReadyDataset(_IndexMixin, Dataset):
    """Map-style (val / test): item i = record index[i] of the split, fixed order. A DataLoader
    batch is read in one call (__getitems__, threaded) instead of one pread per item."""

    def __init__(self, root: str, index_dir: str, split: str = "val", transform=None, max_items: int = 0,
                 device_decode: bool = False, threads: int = 16, max_open: int = 1024, **_):
        self._load_index(root, index_dir, split, device_decode)
        self.transform = transform
        self._check_transform()
        self.threads, self.max_open = int(threads), int(max_open)
        self.n = self.n_index if not max_items else min(int(max_items), self.n_index)
        self._rec: Optional[_Records] = None

    def __len__(self) -> int:
        return self.n

    def _reader(self) -> _Records:
        if getattr(self, "_rec", None) is None:  # one reader per worker process
            self._rec = _Records(self.ready_root, self.tars, max_open=self.max_open, threads=self.threads)
        return self._rec

    def __getitems__(self, ids):
        raw = self._reader().read(np.asarray(self.index[np.asarray(ids, dtype=np.int64)]))
        if self.device_decode:
            return list(raw)
        x = records_to_tensor(raw, self.mean, self.std)
        return [self.transform(t) if self.transform is not None else t for t in x]

    def __getitem__(self, i: int):
        return self.__getitems__([i])[0]


class S2NAIPReadyIterable(_IndexMixin, IterableDataset):
    """Streaming train set (see module docstring)."""

    def __init__(self, root: str, index_dir: str, split: str = "train", transform=None, chunk: int = 2048,
                 seed: int = 0, max_open: int = 4096, device_decode: bool = False, threads: int = 16, **_):
        self._load_index(root, index_dir, split, device_decode)
        self.transform = transform
        self._check_transform()
        self.chunk = int(chunk)
        self.seed = int(seed)
        self.max_open = int(max_open)
        self.threads = int(threads)
        self.n = self.n_index
        self.n_blocks = (self.n + self.chunk - 1) // self.chunk
        # set by DataModule.train_dataloader (same protocol as MajorTOM's streaming mixin)
        self._shared_epoch = None
        self._rank_world: Optional[Tuple[int, int]] = None
        self._stream_epoch = 0
        self._epoch_iters: Optional[int] = None
        self._epoch_batch: Optional[int] = None

    def set_epoch_length(self, iters: int, per_rank_batch: int) -> None:
        self._epoch_iters, self._epoch_batch = int(iters), int(per_rank_batch)

    def __len__(self) -> int:
        if self._epoch_iters is not None and self._epoch_batch is not None:
            return self._epoch_iters * self._epoch_batch
        return self.n

    def _rank_world_now(self) -> Tuple[int, int]:
        if self._rank_world is not None:
            return self._rank_world
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def _block(self, k: int) -> np.ndarray:
        """Global chunk k of the endless stream: pass 0 = the shuffled index as stored, pass
        p >= 1 = its blocks in a seeded permutation."""
        p, j = divmod(k, self.n_blocks)
        if p > 0:
            j = int(np.random.default_rng((self.seed, p)).permutation(self.n_blocks)[j])
        return np.asarray(self.index[j * self.chunk:(j + 1) * self.chunk])

    def __iter__(self):
        epoch = self._stream_epoch
        if self._shared_epoch is not None and self._shared_epoch.value >= 0:
            epoch = int(self._shared_epoch.value)
        self._stream_epoch = epoch + 1
        rank, world = self._rank_world_now()
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        total, gid = world * nw, rank * nw + wid
        # samples one epoch consumes globally; without a pinned length, one pass
        per_epoch = (self._epoch_iters * self._epoch_batch * world) if self._epoch_iters else self.n
        k0 = epoch * ((per_epoch + self.chunk - 1) // self.chunk)
        if gid == 0:
            aligned = ""
            if self._epoch_iters:
                per_worker = self._epoch_iters * self._epoch_batch / nw  # images, DataLoader round-robin
                aligned = (" (aligned: each worker reads whole chunks)" if per_worker % self.chunk == 0 else
                           f" (NOT chunk-aligned: {per_worker / self.chunk:.2f} chunks per worker)")
            print(f"S2NAIP stream epoch {epoch}: chunk {k0} of {self.n_blocks}/pass, {world} rank(s) x "
                  f"{nw} workers x {self.threads} threads, {self.n:,} images, "
                  f"{'device' if self.device_decode else 'cpu'} decode{aligned}", flush=True)
        # One reader per worker process, kept across epochs (persistent workers): its open files
        # stay warm. Not closed when an epoch's generator ends, since that can happen after the
        # next epoch's generator has started; the process exit closes the files.
        if getattr(self, "_rec", None) is None:
            self._rec = _Records(self.ready_root, self.tars, self.max_open, self.threads)
        rec = self._rec
        rng = np.random.default_rng((self.seed, epoch, gid))
        k = k0 + gid
        while True:                         # the DataLoader stops the epoch
            idx = self._block(k)
            k += total
            raw = rec.read(idx)
            order = rng.permutation(len(idx))
            if self.device_decode:
                for j in order:
                    yield raw[j]
                continue
            for s in range(0, len(order), 256):
                x = records_to_tensor(raw[order[s:s + 256]], self.mean, self.std)
                for t in x:
                    yield self.transform(t) if self.transform is not None else t
